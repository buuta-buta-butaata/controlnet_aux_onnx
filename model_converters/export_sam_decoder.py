import torch
from torch.export import Dim
from torch.nn import functional as F
from controlnet_aux.segment_anything import SamDetector

from util import export_onnx

from controlnet_aux.segment_anything.utils.amg import MaskData


# From: https://github.com/huggingface/controlnet_aux/blob/v0.0.10/src/controlnet_aux/segment_anything/utils/amg.py#L156-L176
# int16だとReduceSumが対応してないからint32にcast
def calculate_stability_score_patched(
    masks: torch.Tensor, mask_threshold: float, threshold_offset: float
) -> torch.Tensor:
    """
    Computes the stability score for a batch of masks. The stability
    score is the IoU between the binary masks obtained by thresholding
    the predicted mask logits at high and low values.
    """
    # One mask is always contained inside the other.
    # Save memory by preventing unnecessary cast to torch.int64
    intersections = (
        (masks > (mask_threshold + threshold_offset))
        .sum(-1, dtype=torch.int32)
        .sum(-1, dtype=torch.int32)
    )
    unions = (
        (masks > (mask_threshold - threshold_offset))
        .sum(-1, dtype=torch.int32)
        .sum(-1, dtype=torch.int32)
    )
    return intersections / unions

def export():
    name = "sam_decoder"
    model = SamDetector.from_pretrained("dhkim2810/MobileSAM", model_type="vit_t", filename="mobile_sam.pt")
    shape = (1, 256, 64, 64)

    model.mask_generator.points_per_batch = 1

    wrapper = Wrapper(model)
    dummy_input = (
        torch.randn(shape, dtype=torch.float32),
        torch.randn((1, 1, 2), dtype=torch.float32),
        torch.randint(low=0, high=1024, size=(2,), dtype=torch.int64),
        torch.randint(low=0, high=1024, size=(2,), dtype=torch.int64),
    )

    # result = wrapper.forward(*dummy_input)
    # print(result[0].shape)
    # print(result[0])
    # exit()

    input_names = ["image_embeddings", "point_coords", "input_size", "original_size"]
    output_names = ["masks", "iou_preds"]
    export_onnx(name, wrapper, shape,
                dummy_input=dummy_input,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=None,
                )

class Wrapper(torch.nn.Module):
    def __init__(self, orig_model):
        super().__init__()
        self.orig_model = orig_model

    def forward(self, image_embeddings, point_coords, input_size, original_size):
        pred_iou_thresh = 0.88
        mask_threshold = 0.0
        stability_score_thresh = 0.95
        stability_score_offset = 1.0

        predictor = self.orig_model.mask_generator.predictor
        sam = predictor.model

        point_labels = torch.ones(point_coords.shape[:2], dtype=torch.int64)

        points = (point_coords, point_labels)
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=points,
            boxes=None,
            masks=None,
        )

        masks, iou_preds = sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=True,
        )
        masks = sam.postprocess_masks(masks, tuple(input_size), tuple(original_size))

        stability_score = calculate_stability_score_patched(
            masks, mask_threshold, stability_score_offset
        )
        keep_mask = iou_preds > pred_iou_thresh
        keep_mask2 = stability_score >= stability_score_thresh
        filter = torch.logical_and(keep_mask, keep_mask2)

        masks = masks > mask_threshold

        return masks[filter], iou_preds[filter]

if __name__ == "__main__":
    export()

