import cv2
import numpy as np
from scipy.fftpack import dct, idct
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import os

BLOCK_SIZE = 8
COORDS = [(1, 4), (2, 3)]
ARNOLD_ITER = 10

def arnold_transform(img, iterations):
    N = img.shape[0]
    res = np.copy(img)
    for _ in range(iterations):
        new_img = np.zeros_like(res)
        for y in range(N):
            for x in range(N):
                new_img[(y + x) % N, (y + 2 * x) % N] = res[y, x]
        res = new_img
    return res


def inverse_arnold(img, iterations):
    N = img.shape[0]
    res = np.copy(img)
    for _ in range(iterations):
        new_img = np.zeros_like(res)
        for y in range(N):
            for x in range(N):
                new_img[(2 * y - x) % N, (x - y) % N] = res[y, x]
        res = new_img
    return res

def get_dct(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')


def get_idct(block):
    return idct(idct(block.T, norm='ortho').T, norm='ortho')

def calculate_metrics_wm(orig_wm, extr_wm):
    orig_bin = (orig_wm > 128).astype(int)
    extr_bin = (extr_wm > 128).astype(int)

    nc = np.sum(orig_bin * extr_bin) / np.sqrt(
        np.sum(orig_bin ** 2) * np.sum(extr_bin ** 2)
    )

    ber = np.sum(orig_bin != extr_bin) / orig_bin.size
    return nc, ber

def embed_watermark(host_img, watermark):
    h, w = host_img.shape
    wm_h, wm_w = watermark.shape
    num_bits = wm_h * wm_w

    scrambled_wm = arnold_transform(
        (watermark > 128).astype(np.uint8), ARNOLD_ITER
    )
    wm_bits = scrambled_wm.flatten()

    blocks_info = []
    for i in range(0, h, BLOCK_SIZE):
        for j in range(0, w, BLOCK_SIZE):
            block = host_img[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]
            variance = np.var(block)
            blocks_info.append({'pos': (i, j), 'var': variance})

    blocks_info.sort(key=lambda x: x['var'])
    selected_blocks = blocks_info[:num_bits]

    watermarked_img = host_img.astype(np.float32)

    for idx, block_meta in enumerate(selected_blocks):
        i, j = block_meta['pos']
        block = watermarked_img[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]

        dct_block = get_dct(block)

        P1 = dct_block[COORDS[0]]
        P2 = dct_block[COORDS[1]]
        n = BLOCK_SIZE * BLOCK_SIZE

        Ip = (P1 + P2) / n
        Ap = np.mean(dct_block)
        alpha = Ip + Ap

        if alpha == 0:
            alpha = 1e-6

        q = Ap / alpha

        Ew = P1 + P2
        bit = wm_bits[idx]
        if bit == 1:
            if Ew <= q:
                Ew_new = q + alpha
            else:
                Ew_new = Ew
        else:
            if Ew > q:
                Ew_new = q - alpha
            else:
                Ew_new = Ew

        diff = (Ew_new - Ew) / 2
        dct_block[COORDS[0]] += diff
        dct_block[COORDS[1]] += diff

        watermarked_img[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = get_idct(dct_block)

    return np.clip(watermarked_img, 0, 255).astype(np.uint8), selected_blocks

def extract_watermark(wm_img, selected_blocks, wm_shape):
    extracted_bits = []

    for block_meta in selected_blocks:
        i, j = block_meta['pos']
        block = wm_img[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]

        dct_block = get_dct(block)

        P1 = dct_block[COORDS[0]]
        P2 = dct_block[COORDS[1]]
        n = BLOCK_SIZE * BLOCK_SIZE

        Ip = (P1 + P2) / n
        Ap = np.mean(dct_block)
        alpha = Ip + Ap

        if alpha == 0:
            alpha = 1e-6

        q = Ap / alpha
        Ew = P1 + P2

        if Ew > q:
            extracted_bits.append(1)
        else:
            extracted_bits.append(0)

    bits_np = np.array(extracted_bits).reshape(wm_shape)
    recovered = inverse_arnold(bits_np, ARNOLD_ITER)

    return recovered

def apply_attack(image, attack_type, jpeg_quality=50):
    if attack_type == 'jpeg':
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
        _, enc = cv2.imencode('.jpg', image, encode_param)
        return cv2.imdecode(enc, 0)

    elif attack_type == 'noise':
        gauss = np.random.normal(0, 5, image.shape)
        noisy = image.astype(np.float32) + gauss
        return np.clip(noisy, 0, 255).astype(np.uint8)

    elif attack_type == 'median':
        return cv2.medianBlur(image, 3)

    elif attack_type == 'crop':
        h, w = image.shape
        return image[h//4:3*h//4, w//4:3*w//4]

    return image

def run_full_test(host_path, wm_path):
    host = cv2.imread(host_path, 0)
    wm = cv2.imread(wm_path, 0)
    wm = cv2.resize(wm, (32, 32))

    print(f"\n--- {host_path} ---")

    wm_img, blocks = embed_watermark(host, wm)

    psnr_val = psnr_metric(host, wm_img)
    ssim_val = ssim_metric(host, wm_img)

    print(f"PSNR={psnr_val:.2f} dB, SSIM={ssim_val:.4f}")

    for attack in ['none', 'jpeg', 'noise', 'median']:
        if attack == 'none':
            attacked = wm_img
        elif attack == 'jpeg':
            attacked = apply_attack(wm_img, 'jpeg', jpeg_quality=50)
        else:
            attacked = apply_attack(wm_img, attack)

        extr = extract_watermark(attacked, blocks, wm.shape)
        nc, ber = calculate_metrics_wm(wm, extr * 255)

        print(f"{attack}: NC={nc:.4f}, BER={ber:.4f}")


if __name__ == "__main__":

    test_images = [
        'test_images/lena_gray_512.tif',
        'test_images/mandril_gray.tif',
        'test_images/peppers_gray.tif',
        'test_images/boat.png',
        'test_images/jetplane.tif'
    ]

    for img_p in test_images:
        if os.path.exists(img_p):
            run_full_test(img_p, 'test_images/watermark.png')
