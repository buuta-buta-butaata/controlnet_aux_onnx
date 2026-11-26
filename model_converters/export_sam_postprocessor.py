import torch
from torch.export import Dim
from torchvision.ops.boxes import batched_nms

from util import export_onnx, batch, height, width

from controlnet_aux.segment_anything.utils.amg import MaskData


# From: https://github.com/huggingface/controlnet_aux/blob/v0.0.10/src/controlnet_aux/segment_anything/utils/amg.py#L303-L346
# ONNXエクスポート用に明示的にCastしておくように修正
def batched_mask_to_box_patched(masks):
    """
    Calculates boxes in XYXY format around masks. Return [0,0,0,0] for
    an empty mask. For input shape C1xC2x...xHxW, the output shape is C1xC2x...x4.
    """
    # マスクが0枚の場合はレアケース、かつ、onnxでの制御が困難なので、コメントアウト
    # torch.max below raises an error on empty inputs, just skip in this case
    # if torch.numel(masks) == 0:
    #     return torch.zeros(*masks.shape[:-2], 4, device=masks.device)

    # Normalize shape to CxHxW
    shape = masks.shape
    h, w = shape[-2:]
    if len(shape) > 2:
        masks = masks.flatten(0, -3)
    else:
        masks = masks.unsqueeze(0)

    # Get top and bottom edges
    in_height, _ = torch.max(masks, dim=-1)
    in_height_coords = in_height.to(torch.int32) * torch.arange(h, device=in_height.device)[None, :]
    bottom_edges, _ = torch.max(in_height_coords, dim=-1)
    in_height_coords = in_height_coords + h * (~in_height).to(torch.int32)
    top_edges, _ = torch.min(in_height_coords, dim=-1)

    # Get left and right edges
    in_width, _ = torch.max(masks, dim=-2)
    in_width_coords = in_width.to(torch.int32) * torch.arange(w, device=in_width.device)[None, :]
    right_edges, _ = torch.max(in_width_coords, dim=-1)
    in_width_coords = in_width_coords + w * (~in_width).to(torch.int32)
    left_edges, _ = torch.min(in_width_coords, dim=-1)

    # If the mask is empty the right edge will be to the left of the left edge.
    # Replace these boxes with [0, 0, 0, 0]
    empty_filter = (right_edges < left_edges) | (bottom_edges < top_edges)
    out = torch.stack([left_edges, top_edges, right_edges, bottom_edges], dim=-1)
    out = out * (~empty_filter).unsqueeze(-1)

    # Return to original shape
    if len(shape) > 2:
        out = out.reshape(*shape[:-2], 4)
    else:
        out = out[0]

    return out

def export():
    name = "sam_postprocessor"
    shape = (2, 512, 512)

    wrapper = Wrapper()
    dynamic_shapes = {
        "masks": {0: batch, 1: height, 2: width},
        "iou_preds": {0: batch},
        # "seed": {0: batch},
    }
    dummy_input = (
        torch.randint(low=0, high=2, size=shape, dtype=torch.bool),
        torch.randn((2, ), dtype=torch.float32),
        # torch.randn((2, ), dtype=torch.float32),
    )
    output_names = ["output"]

    # result = wrapper.forward(*dummy_input)
    # print(result[0].shape)
    # print(result[0])
    # exit()

    input_names = list(dynamic_shapes.keys())
    export_onnx(name, wrapper, shape,
                dummy_input=dummy_input,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=dynamic_shapes,
                # Windowns11, arm64, onnxruntime==1.30.0の環境において、
                # opset>=22だとRandomUniformLikeがNOT_IMPLEMENTEDだったので、21に固定
                opset=21,
                )

class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()

    # torch.onnx.exportで、onnxにseedを渡せなかったので、
    # seedを固定するのはいったん諦める
    # def forward(self, masks, iou_preds, seed):
    def forward(self, masks, iou_preds):
        """
        masks: (N, H, W) bool
        iou_preds: (N) float32
        return: (1, C, H, W) uint8
        """
        box_nms_thresh = 0.7

        boxes = batched_mask_to_box_patched(masks)

        keep_by_nms = batched_nms(
            boxes.float(),
            iou_preds,
            torch.zeros_like(boxes[:, 0]),
            iou_threshold=box_nms_thresh,
        )
        segmentations = masks[keep_by_nms]

        # masks to image
        N, H, W = segmentations.shape

        areas = segmentations.sum(-1).sum(-1)
        # indices = torch.argsort(areas, descending=True, stable=True)
        indices = torch.argsort(areas, descending=True)
        segmentations = torch.index_select(segmentations, 0, indices)

        # 色のランダム生成をする際、背景色が黒になる可能性(all zeroの場合)は除外しておく
        colors = torch.randint(1, 256, (N, 3)).to(torch.float32)

        # 1. 背景（黒: [0,0,0]）をインデックス0として先頭に追加する
        # これにより、どのマスクもTrueでない画素はインデックス0（黒）が選ばれる
        bg_mask = torch.ones((1, H, W), dtype=torch.bool)
        all_masks = torch.cat([bg_mask, segmentations], dim=0)  # (N+1, H, W)

        bg_color = torch.zeros(
            (1, colors.shape[1]), dtype=colors.dtype
        )
        all_colors = torch.cat([bg_color, colors], dim=0)  # (N+1, C)

        # 2. 各マスクにインデックス番号 (0, 1, ..., N) を割り当てる
        # ONNXでの型互換性を高めるため int64 (long) を使用
        indices = torch.arange(
            N + 1, dtype=torch.int64
        ).view(-1, 1, 1)

        # Trueの箇所にインデックス番号を入れ、Falseの箇所は0にする
        # masksは面積降順（後ろほど上に重ねる）なので、各画素の最大インデックスが最終的に見える色になる
        masked_indices = torch.where(
            all_masks, indices, torch.zeros_like(indices)
        )
        top_idx = masked_indices.max(dim=0).values  # (H, W)

        # 3. 取得した最大インデックスを使って colors から色を取得する
        # all_colors[top_idx] は (H, W, C) になる
        colored_img = all_colors[top_idx]  # (H, W, C)

        # 4. 出力形式 (1, C, H, W) に次元を並べ替え・追加
        output = colored_img.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        output = (output.to(torch.float32) / 255.0).clip(0.0, 1.0)

        return output

if __name__ == "__main__":
    export()

