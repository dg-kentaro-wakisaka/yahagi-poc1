import glob
import os
import shutil

import cv2
import numpy as np
from tqdm import tqdm

# --- 設定項目 ---

# # 画像が保存されている入力ディレクトリ
# # INPUT_DIR = "/workspace/bp_vqa_infer/tmp/data/施工図/基礎伏図"
# INPUT_DIR = "/workspace/bp_vqa_infer/tmp/密度推定/data/masked/基礎伏図"
# # 結果を保存する出力ディレクトリ
# # OUTPUT_DIR = "/workspace/bp_vqa_infer/tmp/密度推定/data/outputs/基礎伏図"
# OUTPUT_DIR = "/workspace/bp_vqa_infer/tmp/密度推定/data/outputs/masked/基礎伏図"
# 画像が保存されている入力ディレクトリ
# INPUT_DIR = "/workspace/bp_vqa_infer/tmp/data/施工図/杭伏図"
INPUT_DIR = "/workspace/bp_vqa_infer/tmp/密度推定/data/masked/杭伏図"
# 結果を保存する出力ディレクトリ
# OUTPUT_DIR = "/workspace/bp_vqa_infer/tmp/密度推定/data/outputs/杭伏図"
OUTPUT_DIR = "/workspace/bp_vqa_infer/tmp/密度推定/data/outputs/masked/杭伏図"

# 一時ファイルを保存するディレクトリ
TEMP_DIR = "./temp_memmap"

# 処理対象の画像拡張子
IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]

# 密度の計算に使用するウィンドウサイズ（ピクセル単位）
# WINDOW_SIZE = 128
WINDOW_SIZE = 256
# 密度マップの解像度を調整するストライド（ピクセル単位）
# 小さいほど高解像度になるが、計算時間とファイルサイズが増加する
STRIDE = 32

# ヒートマップの透明度 (0.0: 完全透明, 1.0: 完全不透明)
HEATMAP_ALPHA = 0.6

# --- コード本体 ---


def calculate_density_map(image_path, temp_path, window_size, stride):
    """
    単一の画像の密度マップを計算し、memmapとして一時保存する。
    """
    # 画像をグレースケールで読み込み
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print(f"警告: ファイルを読み込めませんでした: {image_path}")
        return None, 0, 0

    h, w = img_gray.shape

    # 二値化（大津の二値化）。線や文字が白(255)、背景が黒(0)になるように反転
    # _, img_binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # _, img_binary = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, img_binary = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY_INV)

    # 密度計算のため、値を0-1の浮動小数点数に変換
    img_float = img_binary.astype(np.float32) / 255.0

    # ボックスフィルタを使って、ウィンドウ内のピクセル値の合計を高速に計算
    # ksizeはウィンドウサイズ。正規化しない(normalize=False)ことで合計値が得られる
    # boxFilterは内部的にGPUも利用できるため高速
    sum_kernel = np.ones((window_size, window_size), np.float32)
    # img_sum = cv2.filter2D(img_float, -1, sum_kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    img_sum = cv2.filter2D(img_float, -1, sum_kernel, anchor=(-1, -1), borderType=cv2.BORDER_REPLICATE)

    # ストライドに合わせてデータを間引くことで、密度マップを作成
    density_map = img_sum[::stride, ::stride]

    # memmapファイルを作成して密度マップを保存
    # これにより、巨大な配列をメモリに載せずに済む
    memmap_shape = density_map.shape
    density_memmap = np.memmap(temp_path, dtype="float32", mode="w+", shape=memmap_shape)
    density_memmap[:] = density_map[:]

    # メモリをフラッシュしてディスクに書き込みを保証
    density_memmap.flush()

    # この画像の最大・最小密度を返す
    # ウィンドウ内の最大ピクセル数は window_size * window_size
    max_density = density_map.max()
    min_density = density_map.min()

    return memmap_shape, min_density, max_density


def generate_and_save_heatmap(image_path, memmap_path, memmap_shape, output_dir, global_min, global_max):
    """
    memmapから密度マップを読み込み、共通スケールでヒートマップを生成・保存する。
    """
    # 元の画像をカラーで読み込み
    img_original = cv2.imread(image_path, cv2.IMREAD_COLOR)
    h, w, _ = img_original.shape

    # 一時保存された密度マップを読み込みモードで開く
    density_map = np.memmap(memmap_path, dtype="float32", mode="r", shape=memmap_shape)

    # 密度の範囲をグローバルな最小・最大値でクリッピング
    density_map_clipped = np.clip(density_map, global_min, global_max)

    # 0-255の範囲に正規化して、8bit整数に変換
    scale = 255.0 / (global_max - global_min)
    density_normalized = ((density_map_clipped - global_min) * scale).astype(np.uint8)

    # カラーマップを適用してヒートマップを生成
    heatmap_color = cv2.applyColorMap(density_normalized, cv2.COLORMAP_JET)

    # 元の画像サイズにヒートマップをリサイズ
    heatmap_resized = cv2.resize(heatmap_color, (w, h), interpolation=cv2.INTER_LINEAR)

    # --- ファイルを保存 ---
    base_filename = os.path.splitext(os.path.basename(image_path))[0]

    # 1. ヒートマップ単体を保存
    heatmap_only_path = os.path.join(output_dir, f"{base_filename}_heatmap_only.png")
    cv2.imwrite(heatmap_only_path, heatmap_resized)

    # 2. 元の画像と重ね合わせた画像を保存
    overlayed_image = cv2.addWeighted(img_original, 1 - HEATMAP_ALPHA, heatmap_resized, HEATMAP_ALPHA, 0)
    overlayed_path = os.path.join(output_dir, f"{base_filename}_overlayed.png")
    cv2.imwrite(overlayed_path, overlayed_image)

    # --- 3値化ヒートマップの生成と保存 ---
    # 0-255の正規化密度マップを3つの値（低, 中, 高）に分類する
    # しきい値は値域を3等分する点に設定
    thresh1 = 255 / 3
    thresh2 = 255 * 2 / 3

    # 3つの代表値（0, 127, 255）を使って3値化マップを作成
    density_ternary_8bit = np.zeros_like(density_normalized)
    density_ternary_8bit[density_normalized >= thresh1] = 127
    density_ternary_8bit[density_normalized >= thresh2] = 255

    # カラーマップを適用して3値のヒートマップを生成
    heatmap_ternary_color = cv2.applyColorMap(density_ternary_8bit, cv2.COLORMAP_JET)

    # 元の画像サイズにヒートマップをリサイズ（最近傍補間で色の境界を維持）
    heatmap_ternary_resized = cv2.resize(heatmap_ternary_color, (w, h), interpolation=cv2.INTER_NEAREST)

    # 3. 元の画像と3値化ヒートマップを重ね合わせた画像を保存
    overlayed_ternary_image = cv2.addWeighted(
        img_original, 1 - HEATMAP_ALPHA, heatmap_ternary_resized, HEATMAP_ALPHA, 0
    )
    overlayed_ternary_path = os.path.join(output_dir, f"{base_filename}_overlayed_ternary.png")
    cv2.imwrite(overlayed_ternary_path, overlayed_ternary_image)


def main():
    """
    メイン処理
    """
    print("--- 初期設定 ---")
    # 出力ディレクトリと一時ディレクトリを作成
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)  # 古い一時ファイルを削除
    os.makedirs(TEMP_DIR, exist_ok=True)

    # 処理対象の画像リストを取得
    image_paths = []
    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

    if not image_paths:
        print(f"エラー: 入力ディレクトリ '{INPUT_DIR}' に画像ファイルが見つかりません。")
        return

    image_paths = sorted(image_paths)  # 処理順を安定化
    image_paths = image_paths[:4]  # 必要に応じて減らす
    print(f"image_paths: {image_paths}")
    input("Press Enter to continue...")

    print(f"対象画像数: {len(image_paths)} 枚")

    # --- フェーズ1: 全画像の密度を計算し、グローバルな最大・最小値を取得 ---
    print("\n--- フェーズ1: 密度マップの計算とグローバルスケールの決定 ---")
    global_min_density = float("inf")
    global_max_density = float("-inf")
    memmap_info = {}  # 各画像のmemmap情報を保存する辞書

    for image_path in tqdm(image_paths, desc="密度計算中"):
        base_filename = os.path.splitext(os.path.basename(image_path))[0]
        temp_path = os.path.join(TEMP_DIR, f"{base_filename}.mmap")

        shape, min_d, max_d = calculate_density_map(image_path, temp_path, WINDOW_SIZE, STRIDE)

        if shape is not None:
            memmap_info[image_path] = {"path": temp_path, "shape": shape}
            global_min_density = min(global_min_density, min_d)
            global_max_density = max(global_max_density, max_d)

    if not memmap_info:
        print("エラー: どの画像からも密度を計算できませんでした。")
        return

    print(f"グローバル密度スケール: 最小={global_min_density:.2f}, 最大={global_max_density:.2f}")

    # --- フェーズ2: 共通スケールでヒートマップを生成・保存 ---
    print("\n--- フェーズ2: ヒートマップの生成と保存 ---")
    for image_path, info in tqdm(memmap_info.items(), desc="ヒートマップ生成中"):
        generate_and_save_heatmap(
            image_path, info["path"], info["shape"], OUTPUT_DIR, global_min_density, global_max_density
        )

    # --- クリーンアップ ---
    print("\n--- クリーンアップ ---")
    try:
        shutil.rmtree(TEMP_DIR)
        print(f"一時ディレクトリ '{TEMP_DIR}' を削除しました。")
    except OSError as e:
        print(f"エラー: 一時ディレクトリの削除に失敗しました: {e.strerror}")

    print(f"\n処理が完了しました。結果は '{OUTPUT_DIR}' に保存されています。")


if __name__ == "__main__":
    main()
