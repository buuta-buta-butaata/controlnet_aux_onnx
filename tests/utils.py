import glob
import numpy as np
import os

IMAGE_DIR = rf"{os.path.dirname(__file__)}/test_images"


# ==========================================
# 📦 共通ユーティリティ
# ==========================================
def get_test_images():
    """指定されたディレクトリから画像パスのリストを取得する"""
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
        image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext.upper())))
    return sorted(list(set(image_paths)))

def check_match_rate_for_sam(original_output, onnx_output, image_path, model_name, tolerance, required_match_rate, id=""):
    # 検証
    assert original_output.shape == onnx_output.shape, f"形状が一致しません: Original {original_output.shape} vs ONNX {onnx_output.shape}"

    def rgb2gray(rgb):
        return np.dot(rgb[..., :3], [0.2989, 0.5870, 0.1140])

    # from PIL import Image
    # path = image_path
    # result_img = original_output
    # file_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], f"{model_name}_color_0.png")
    # os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Image.fromarray(result_img).save(file_path)

    # result_img = onnx_output
    # file_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], f"{model_name}_color_1.png")
    # os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Image.fromarray(result_img).save(file_path)

    # samは配色がランダムで、torchとonnxでrandom generatorが異なるためseedを指定しても一致させることができない
    # そのため、ここでは画像を2値化して一致率を算出することで代用
    original_output = rgb2gray(original_output)
    onnx_output = rgb2gray(onnx_output)

    original_output[original_output > 0] = 255
    onnx_output[onnx_output > 0] = 255

    absolute_diff = np.abs(onnx_output.astype(np.int32) - original_output.astype(np.int32))
    is_perfect_match = absolute_diff == 0
    match_rate = np.mean(is_perfect_match)

    # from PIL import Image
    # path = image_path
    # result_img = original_output
    # file_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], f"{model_name}_binary_0.png")
    # os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Image.fromarray(result_img).convert("L").save(file_path)

    # result_img = onnx_output
    # file_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], f"{model_name}_binary_1.png")
    # os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Image.fromarray(result_img).convert("L").save(file_path)

    print(f"\n    match rate: {match_rate * 100:>8.3f}%, max diff: {np.max(absolute_diff):>3}", end=", ")

    assert match_rate >= required_match_rate and np.max(absolute_diff) <= tolerance[0], (
        f"\nモデル [{model_name}] - 画像 {os.path.basename(image_path)} の精度が基準未満です。\n"
        f"一致率: {match_rate * 100:.3f}% (目標: {required_match_rate * 100:.1f}%以上)\n"
        f"最大誤差: {np.max(absolute_diff):.4f}"
    )

def check_match_rate_common(original_output, onnx_output, image_path, model_name, tolerance, required_match_rate, id=""):
    # 検証
    assert original_output.shape == onnx_output.shape, f"形状が一致しません: Original {original_output.shape} vs ONNX {onnx_output.shape}"

    # For CPU(fp32 precision)
    # 輝度値のチェック
    # ピクセル値の誤差を許容するため assert_allclose を使用
    # atol (絶対誤差許容値) は実行環境(PyTorch、OnnxRuntime)の違いによる誤差を考慮して 1 に設定
    # np.testing.assert_allclose(
    #     onnx_output,
    #     original_output,
    #     rtol=0,
    #     atol=1,
    #     err_msg=f"画像 {os.path.basename(image_path)} の出力値が元の実装と一致しません。"
    # )

    # absolute_diff = np.abs(onnx_output - original_output)
    absolute_diff = np.abs(onnx_output.astype(np.int32) - original_output.astype(np.int32))
    is_perfect_match = absolute_diff == 0
    match_rate = np.mean(is_perfect_match)

    # print(onnx_output)
    # print(original_output)

    # path = image_path
    # result_img = original_output
    # file_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], f"{model_name}_{id}_0.png")
    # os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Image.fromarray(result_img).save(file_path)

    # result_img = onnx_output
    # file_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], f"{model_name}_{id}_1.png")
    # os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Image.fromarray(result_img).save(file_path)

    print(f"\n    match rate: {match_rate * 100:>8.3f}%, max diff: {np.max(absolute_diff):>3}", end=", ")

    assert match_rate >= required_match_rate and np.max(absolute_diff) <= tolerance[0], (
        f"\nモデル [{model_name}] - 画像 {os.path.basename(image_path)} の精度が基準未満です。\n"
        f"一致率: {match_rate * 100:.3f}% (目標: {required_match_rate * 100:.1f}%以上)\n"
        f"最大誤差: {np.max(absolute_diff):.4f}"
    )

