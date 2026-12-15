// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! MiMo-V2 Omni image support, mirroring
//! `vllm/transformers_utils/processors/mimo_v2_omni.py` (`MiMoOmniProcessor`).
//!
//! The checkpoint's `preprocessor_config.json` carries Qwen2.5-VL defaults (CLIP
//! normalization, a Qwen2-VL pixel budget), but MiMo's own processor reads its
//! geometry from the model config's `processor_config` (patch 16, merge 2,
//! temporal 2, 8192..8388608 pixels) and normalizes on the 0..255 scale with
//! ImageNet statistics: `(x - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]`,
//! which is `IMAGENET_MEAN/STD` after the 1/255 rescale. Resizing is bilinear.
//!
//! The chat template already writes `<|vision_start|><|image_pad|><|vision_end|>`
//! per image, so only the single `<|image_pad|>` placeholder expands, to one pad
//! token (`image_token_id`) per merged patch: `grid_t * grid_h * grid_w / 4`.
//! Each block of the ViT is served by the shared Qwen2-VL patch pipeline
//! (`Qwen2VLProcessor`), whose grid, patch order and `image_grid_thw` output
//! match the reference processor's `_flatten_visual`.

use std::collections::HashMap;

use image::DynamicImage;
use llm_multimodal::encoder_inputs::EncoderDtype;
use llm_multimodal::registry::{ModelRegistryError, RegistryResult};
use llm_multimodal::vision::preprocessor_config::PatchSize;
use llm_multimodal::vision::{Qwen2VLProcessor, TransformError};
use llm_multimodal::{
    EncoderFieldLayouts, FieldLayout, Modality, ModelMetadata, ModelProcessorSpec,
    PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement, TokenId,
    VisionPreProcessor,
};
use serde_json::Value;

const MODEL_TYPE: &str = "mimo_v2";
const IMAGE_PLACEHOLDER: &str = "<|image_pad|>";

/// `MiMoOmniProcessor` defaults, used when `processor_config` omits a field.
const PATCH_SIZE: usize = 16;
const MERGE_SIZE: usize = 2;
const TEMPORAL_PATCH_SIZE: usize = 2;
const MIN_PIXELS: usize = 8192;
const MAX_PIXELS: usize = 8_388_608;
/// PIL bilinear (2): the reference resizes with `F.interpolate(mode="bilinear")`.
const RESAMPLING_BILINEAR: usize = 2;

const IMAGE_GRID_THW_KEY: &str = "image_grid_thw";
const PATCHES_PER_IMAGE_KEY: &str = "patches_per_image";
const PIXEL_VALUES_KEY: &str = "pixel_values";

/// In-repo model spec for MiMo-V2 Omni (`mimo_v2`) images.
pub(super) struct MiMoV2VisionSpec;

impl MiMoV2VisionSpec {
    fn unsupported(&self, modality: Modality) -> ModelRegistryError {
        ModelRegistryError::UnsupportedModality {
            spec: self.name(),
            modality,
        }
    }

    /// Build the image processor: the shared Qwen2-VL patch pipeline with this
    /// checkpoint's geometry and normalization. The `preprocessor_config.json`
    /// values are overridden because the reference processor does not read them
    /// for the fields below (`_transform_single` / `from_hf_config`).
    fn image_processor(
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> MiMoV2ImageProcessor {
        let processor_config = model_config.get("processor_config");
        let field = |key: &str| {
            processor_config
                .and_then(|pc| pc.get(key))
                .and_then(Value::as_u64)
                .map(|value| value as usize)
        };

        let patch_size = field("patch_size").unwrap_or(PATCH_SIZE) as u32;
        let mut config = preprocessor_config.clone();
        config.patch_size = Some(PatchSize {
            height: Some(patch_size),
            width: Some(patch_size),
        });
        config.merge_size = Some(field("merge_size").unwrap_or(MERGE_SIZE));
        config.temporal_patch_size =
            Some(field("temporal_patch_size").unwrap_or(TEMPORAL_PATCH_SIZE));
        config.min_pixels = Some(field("image_min_pixels").unwrap_or(MIN_PIXELS));
        config.max_pixels = Some(field("image_max_pixels").unwrap_or(MAX_PIXELS));
        config.image_mean = Some(PreProcessorConfig::IMAGENET_MEAN.to_vec());
        config.image_std = Some(PreProcessorConfig::IMAGENET_STD.to_vec());
        config.resampling = Some(RESAMPLING_BILINEAR);
        config.do_resize = Some(true);
        config.do_rescale = Some(true);
        config.rescale_factor = Some(1.0 / 255.0);
        config.do_normalize = Some(true);

        MiMoV2ImageProcessor {
            inner: Qwen2VLProcessor::from_preprocessor_config(&config),
        }
    }
}

impl ModelProcessorSpec for MiMoV2VisionSpec {
    fn name(&self) -> &'static str {
        "mimo_v2"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata.config_model_type() == Some(MODEL_TYPE)
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(IMAGE_PLACEHOLDER.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }

    /// The serving engine declares images unlimited for this family (the model's
    /// processing info reports `image: None`), so the engine's advertised limit
    /// or the deployment's override is the bound. Video and audio are not served
    /// here: the reference processor supports them, this spec declares only the
    /// image lane the template and the target model use.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, usize::MAX)]))
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image => Ok(Box::new(Self::image_processor(
                model_config,
                preprocessor_config,
            ))),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let pad_token_id = self.placeholder_token_id(metadata)?;
        // The chat template wraps each image in <|vision_start|> ... <|vision_end|>,
        // so the single <|image_pad|> expands to one pad token per merged patch.
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            IMAGE_PLACEHOLDER,
            pad_token_id,
            &preprocessed.feature_token_counts,
        ))
    }

    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        match modality {
            Modality::Image => EncoderFieldLayouts::new(
                FieldLayout::flat(PATCHES_PER_IMAGE_KEY),
                HashMap::from([
                    (IMAGE_GRID_THW_KEY.to_string(), FieldLayout::Batched),
                    (PATCHES_PER_IMAGE_KEY.to_string(), FieldLayout::Batched),
                ]),
            ),
            _ => EncoderFieldLayouts::default(),
        }
    }

    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        HashMap::from([
            (
                PIXEL_VALUES_KEY.to_string(),
                FieldLayout::flat(PATCHES_PER_IMAGE_KEY),
            ),
            (IMAGE_GRID_THW_KEY.to_string(), FieldLayout::Batched),
            (PATCHES_PER_IMAGE_KEY.to_string(), FieldLayout::Batched),
        ])
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec![IMAGE_GRID_THW_KEY.to_string()]
    }

    fn encoder_input_key_for(&self, modality: Modality) -> Option<String> {
        (modality == Modality::Image).then(|| PIXEL_VALUES_KEY.to_string())
    }
}

/// The reference image processor: Qwen2-VL patch layout with MiMo's geometry and
/// ImageNet normalization.
#[derive(Debug, Clone)]
struct MiMoV2ImageProcessor {
    inner: Qwen2VLProcessor,
}

impl VisionPreProcessor for MiMoV2ImageProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        self.inner.supports_per_image_preprocessing()
    }

    fn supports_bf16_batch_cache(&self) -> bool {
        self.inner.supports_bf16_batch_cache()
    }

    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        self.inner.image_input_elements(width, height)
    }

    fn emits_pixel_bytes(&self) -> bool {
        self.inner.emits_pixel_bytes()
    }

    fn default_mean(&self) -> [f64; 3] {
        PreProcessorConfig::IMAGENET_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        PreProcessorConfig::IMAGENET_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.inner.preprocess(images)
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        self.inner.preprocess_wire(images, dtype)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        self.inner.calculate_num_tokens(width, height)
    }

    fn model_name(&self) -> &'static str {
        "mimo_v2"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        self.inner.get_processed_size()
    }
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgb, RgbImage};
    use llm_multimodal::registry::ModelRegistryError;
    use llm_multimodal::Tokenizer;
    use serde_json::json;

    use super::*;

    struct TestTokenizer;

    impl Tokenizer for TestTokenizer {
        fn token_to_id(&self, token: &str) -> Option<u32> {
            (token == "<|image_pad|>").then_some(151655)
        }

        fn id_to_token(&self, _id: u32) -> Option<String> {
            None
        }

        fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
            None
        }
    }

    fn metadata(config: &Value) -> ModelMetadata<'static> {
        ModelMetadata {
            model_id: "MiMo-V2.6-Flash-MOPD",
            tokenizer: &TestTokenizer,
            config: Box::leak(Box::new(config.clone())),
        }
    }

    fn test_config() -> Value {
        json!({
            "model_type": "mimo_v2",
            "image_token_id": 151655,
            "processor_config": {
                "patch_size": 16,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "image_min_pixels": 8192,
                "image_max_pixels": 8388608,
            },
        })
    }

    fn solid(width: u32, height: u32, rgb: [u8; 3]) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb(rgb)))
    }

    #[test]
    fn matches_mimo_v2_only() {
        let spec = MiMoV2VisionSpec;
        assert!(spec.matches(&metadata(&test_config())));
        assert!(!spec.matches(&metadata(&json!({"model_type": "qwen2_vl"}))));
    }

    #[test]
    fn placeholder_and_limits() {
        let spec = MiMoV2VisionSpec;
        let meta = metadata(&test_config());
        assert_eq!(spec.placeholder_token(&meta).unwrap(), "<|image_pad|>");
        assert_eq!(spec.placeholder_token_id(&meta).unwrap(), 151655);
        let limits = spec.modality_limits(&meta).unwrap();
        assert_eq!(limits.get(&Modality::Image), Some(&usize::MAX));
        assert!(!limits.contains_key(&Modality::Video));
        assert!(!limits.contains_key(&Modality::Audio));
        assert!(matches!(
            spec.vision_processor(
                &test_config(),
                &PreProcessorConfig::default(),
                Modality::Video
            ),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
    }

    /// 256x256 solid red: 16x16 patch grid, 64 merged tokens, and ImageNet
    /// normalization of the pure red channel (~2.25 after (255-123.675)/58.395).
    #[test]
    fn preprocesses_solid_red_like_the_reference() {
        let spec = MiMoV2VisionSpec;
        let processor =
            spec.vision_processor(&test_config(), &PreProcessorConfig::default(), Modality::Image)
                .unwrap();
        let image = solid(256, 256, [255, 0, 0]);
        let preprocessed = processor.preprocess(&[&image]).unwrap();

        assert_eq!(preprocessed.feature_token_counts, vec![64]);
        match preprocessed.model_specific.get(IMAGE_GRID_THW_KEY) {
            Some(llm_multimodal::ModelSpecificValue::IntTensor { data, .. }) => {
                assert_eq!(data, &vec![1, 16, 16]);
            }
            other => panic!("unexpected grid value: {other:?}"),
        }
        match preprocessed.model_specific.get(PATCHES_PER_IMAGE_KEY) {
            Some(llm_multimodal::ModelSpecificValue::IntTensor { data, .. }) => {
                assert_eq!(data, &vec![256]);
            }
            other => panic!("unexpected patches_per_image value: {other:?}"),
        }

        let values = preprocessed.encoder_input.into_f32();
        assert_eq!(values.shape(), &[256, 3 * 2 * 16 * 16]);
        // (255 - 123.675) / 58.395 = 2.249 for red; (0 - 116.28) / 57.12 = -2.036 for green.
        let max = values.iter().fold(f32::MIN, |acc, &v| acc.max(v));
        let min = values.iter().fold(f32::MAX, |acc, &v| acc.min(v));
        assert!((max - 2.249).abs() < 0.01, "red channel max {max}");
        assert!((min - (-2.036)).abs() < 0.01, "green channel min {min}");
    }

    /// The pixel budget comes from the model config, not the Qwen2.5-VL values
    /// in the checkpoint's preprocessor_config.json.
    #[test]
    fn geometry_comes_from_model_config() {
        let spec = MiMoV2VisionSpec;
        let processor =
            spec.vision_processor(&test_config(), &PreProcessorConfig::default(), Modality::Image)
                .unwrap();
        // 64x64 = 4096 px is under min_pixels 8192: beta = sqrt(2), so both sides
        // round up to 96 (6x6 patches of 16) = 9 merged tokens.
        let preprocessed = processor.preprocess(&[&solid(64, 64, [10, 20, 30])]).unwrap();
        assert_eq!(preprocessed.feature_token_counts, vec![9]);
        match preprocessed.model_specific.get(IMAGE_GRID_THW_KEY) {
            Some(llm_multimodal::ModelSpecificValue::IntTensor { data, .. }) => {
                assert_eq!(data, &vec![1, 6, 6]);
            }
            other => panic!("unexpected grid value: {other:?}"),
        }
        let tokens = processor.calculate_num_tokens(256, 256).unwrap();
        assert_eq!(tokens, 64);
    }
}
