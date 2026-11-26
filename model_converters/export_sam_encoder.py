import torch
from torch.export import Dim
from torch.nn import functional as F
from controlnet_aux.segment_anything import SamDetector

from util import export_onnx, batch, height, width


# From: https://github.com/huggingface/controlnet_aux/blob/v0.0.10/src/controlnet_aux/segment_anything/utils/transforms.py#L67-L81
# Remove deepcopy
def apply_coords_torch_patched(
    self, coords, original_size
) -> torch.Tensor:
    old_h, old_w = original_size
    new_h, new_w = self.get_preprocess_shape(
        original_size[0], original_size[1], self.target_length
    )
    coords = coords.to(torch.float)
    coords[..., 0] = coords[..., 0] * (new_w / old_w)
    coords[..., 1] = coords[..., 1] * (new_h / old_h)
    return coords

# From: https://github.com/huggingface/controlnet_aux/blob/v0.0.10/src/controlnet_aux/segment_anything/utils/amg.py#L179-L186
# modified numpy to torch
# dynamic shapeにするとlispaceのエクスポートができないので、arangeで代用
def build_point_grid_torch(n_per_side):
    offset = 1 / (2 * n_per_side)
    d = torch.where(n_per_side == torch.IntTensor([1]), torch.tensor([1]), (1 - offset * 2) / (n_per_side - 1))
    points_one_side = torch.arange(offset.item(), 1, d.item())
    points_x = torch.tile(points_one_side[None, :], (n_per_side, 1))
    points_y = torch.tile(points_one_side[:, None], (1, n_per_side))
    points = torch.stack([points_x, points_y], dim=-1).reshape(-1, 2)
    return points

def export():
    name = "sam_encoder"
    model = SamDetector.from_pretrained("dhkim2810/MobileSAM", model_type="vit_t", filename="mobile_sam.pt")
    shape = (1, 512, 512, 3)

    wrapper = Wrapper(model)
    count = 1
    dynamic_shapes = {
        "image": {0: batch, 1: height, 2: width},
        "points_per_side": {0: count},
    }
    dummy_input = (
        torch.randint(low=0, high=256, size=shape, dtype=torch.uint8),
        torch.randint(low=1, high=32, size=(1,), dtype=torch.int64),
    )
    input_names = list(dynamic_shapes.keys())

    # result = wrapper.forward(*dummy_input)
    # print(result.shape)
    # print(result)
    # exit()

    output_names = ["image_embeddings", "point_coords", "input_size", "original_size"]
    export_onnx(name, wrapper, shape,
                dummy_input=dummy_input,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=dynamic_shapes,
                )

class Wrapper(torch.nn.Module):
    def __init__(self, orig_model):
        super().__init__()
        self.orig_model = orig_model

    def forward(self, image, points_per_side):
        # Input: BGR
        predictor = self.orig_model.mask_generator.predictor
        sam = predictor.model

        # NHWC(uint8)[0-255] BGR -> NCHW(uint8)[0-255] RGB
        image = torch.flip(image, dims=[-1])
        image = image.permute(0, 3, 1, 2)
        original_size = image.shape[-2:]

        transformed_image = predictor.transform.apply_image_torch(image)
        input_size = transformed_image.shape[-2:]
        input_image = sam.preprocess(transformed_image)

        features = sam.image_encoder(input_image)

        points = build_point_grid_torch(points_per_side)
        transformed_points = apply_coords_torch_patched(predictor.transform,
                                                        points,
                                                        tuple(original_size)) * max(original_size)

        return features, transformed_points, torch.tensor(input_size), torch.tensor(original_size)

if __name__ == "__main__":
    export()

