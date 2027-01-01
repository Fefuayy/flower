import cv2
import numpy as np

# ตั้งค่าขนาดหน้าจอ
WIDTH, HEIGHT = 720, 720
NUM_PETALS = 6

# เปลี่ยนเป็น True หากอยากได้สไตล์ตัวอักษร ASCII เรืองแสง
USE_ASCII = False
ASCII_CHARS = ".:*+#@"


def make_stem_and_leaves(t):
    """สร้างก้านดอกและใบไม้โค้งพริ้วตามลม"""
    points = []
    colors = []

    sway = np.sin(t * 1.2) * 18  # ลมพัดเบาๆ

    # --- 1. ก้านดอก ---
    s = np.linspace(0, 1, 90)
    x_s = np.sin(s * np.pi * 0.8) * 18 + sway * (1 - s)
    y_s = s * 300 + 20  # ทอดตัวลงด้านล่าง
    z_s = np.cos(s * np.pi) * 10

    # ทำให้ก้านมีมิติความหนาเล็กน้อย
    for dx in [-1.5, 0, 1.5]:
        pts = np.stack([x_s + dx, y_s, z_s], axis=-1)
        # สีเขียวอมฟ้าเรืองแสง (BGR)
        col = np.zeros_like(pts)
        col[:, 0] = 80 + 40 * (1 - s)  # B
        col[:, 1] = 200 + 55 * (1 - s)  # G
        col[:, 2] = 40 + 40 * (1 - s)  # R
        points.append(pts)
        colors.append(col)

    # --- 2. ใบไม้ 2 ใบ ---
    for side, start_s in [(-1, 0.45), (1, 0.65)]:
        u = np.linspace(0, 1, 28)
        v = np.linspace(-1, 1, 10)
        U, V = np.meshgrid(u, v)

        # จุดเริ่มของใบบนก้าน
        base_x = np.sin(start_s * np.pi * 0.8) * 18 + sway * (1 - start_s)
        base_y = start_s * 300 + 20

        leaf_len = 135
        leaf_width = np.sin(U * np.pi) * 24

        lx = base_x + side * (U * leaf_len) + sway * 0.3 * U
        ly = base_y - np.sin(U * np.pi * 0.7) * 55 + (U**2) * 30 + V * leaf_width
        lz = (V**2) * 12 * np.sin(U * np.pi) + side * 10 * U

        pts = np.stack([lx, ly, lz], axis=-1).reshape(-1, 3)
        b = 60 + 80 * (1 - U)
        g = 170 + 85 * (1 - np.abs(V))
        r = 30 + 60 * (1 - U)
        cols = np.stack([b, g, r], axis=-1).reshape(-1, 3)

        points.append(pts)
        colors.append(cols)

    return np.vstack(points), np.vstack(colors)


def make_lily_head(t):
    """สร้างกลีบดอกลิลลี่ 6 กลีบ และเกสรตรงกลาง"""
    points = []
    colors = []

    sway = np.sin(t * 1.2) * 18
    head_offset_y = 20

    # --- 1. กลีบดอก 6 กลีบ ---
    for p in range(NUM_PETALS):
        # แบ่ง 2 ชั้น (ชั้นใน 3 กลีบ ชั้นนอก 3 กลีบ)
        is_inner = p % 2 == 0
        base_angle = (2 * np.pi / NUM_PETALS) * p + t * 0.25

        u = np.linspace(0, 1, 34)
        v = np.linspace(-1, 1, 18)
        U, V = np.meshgrid(u, v)

        length = 175 if is_inner else 190
        r = U * length
        width_profile = np.sin(U * np.pi) * (1 - 0.25 * U)

        # ความโค้งของกลีบดอกลิลลี่ (บานออกแล้วงุ้มปลาย)
        curve_z = (U**1.7) * 85 - np.sin(U * np.pi) * (25 if is_inner else 10)
        ripple = 0.08 * np.sin(U * 12 - t * 2.5) * (1 - np.abs(V))

        angle_spread = 0.42 * width_profile
        x_local = r * np.cos(V * angle_spread)
        y_local = r * np.sin(V * angle_spread)
        z_local = curve_z + 16 * (V**2) * width_profile + ripple * 28

        # หมุนกลีบตามมุม
        ca, sa = np.cos(base_angle), np.sin(base_angle)
        x = x_local * ca - y_local * sa + sway
        y = (x_local * sa + y_local * ca) * 0.85 + head_offset_y - 45
        z = z_local

        # ไล่สีชมพู-ม่วง-ขาวตรงโคนและขอบกลีบ (BGR)
        b = 185 + 70 * (1 - U)
        g = 50 + 185 * (1 - U) ** 2.2 + 40 * (1 - np.abs(V)) ** 3
        r_col = 230 + 25 * (1 - np.abs(V))

        pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        cols = np.stack([b, g, r_col], axis=-1).reshape(-1, 3)
        points.append(pts)
        colors.append(cols)

    # --- 2. เกสรตรงกลางดอก (Stamens) ---
    for i in range(6):
        ang = (2 * np.pi / 6) * i + t * 0.25 + 0.25
        u = np.linspace(0, 1, 18)
        r = u * 85
        sx = np.cos(ang) * r + sway
        sy = np.sin(ang) * r * 0.85 - (u**1.5) * 40 + head_offset_y - 45
        sz = -(u**1.2) * 35

        pts = np.stack([sx, sy, sz], axis=-1)
        cols = np.zeros_like(pts)
        # ก้านเกสรสีเหลืองทอง ปลายเกสรสีส้มสว่าง
        cols[:, 0] = 60 + 40 * (1 - u)  # B
        cols[:, 1] = 220 * (1 - 0.3 * u)  # G
        cols[:, 2] = 255  # R
        points.append(pts)
        colors.append(cols)

        # อับเรณู (จุดสว่างตรงปลายเกสร)
        tip = pts[-1:]
        tip_col = np.array([[100, 230, 255]])
        points.append(tip)
        colors.append(tip_col)

    return np.vstack(points), np.vstack(colors)


def render_frame(t):
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)

    pts_stem, col_stem = make_stem_and_leaves(t)
    pts_head, col_head = make_lily_head(t)

    pts = np.vstack([pts_stem, pts_head])
    cols = np.vstack([col_stem, col_head])

    # หมุนกล้องมุมเฉียงเล็กน้อยเพื่อให้ดูมีมิติ 3D
    tilt = 0.25 + 0.08 * np.sin(t * 0.6)
    ct, st = np.cos(tilt), np.sin(tilt)
    y_rot = pts[:, 1] * ct - pts[:, 2] * st
    z_rot = pts[:, 1] * st + pts[:, 2] * ct
    x_rot = pts[:, 0]

    # Projection จาก 3D -> 2D
    fov = 620
    depth = fov / (fov + z_rot + 260)
    sx = (WIDTH // 2 + x_rot * depth * 1.15).astype(np.int32)
    sy = (HEIGHT // 2 + (y_rot - 20) * depth * 1.15).astype(np.int32)

    # วาดลงหน้าจอ
    valid = (sx >= 0) & (sx < WIDTH) & (sy >= 0) & (sy < HEIGHT)
    sx, sy, cols = sx[valid], sy[valid], cols[valid]

    if USE_ASCII:
        # วาดแบบตัวอักษร ASCII (เว้นระยะทุกๆ 8 จุดเพื่อไม่ให้แน่นเกินไป)
        for i in range(0, len(sx), 8):
            x, y = int(sx[i]), int(sy[i])
            c = tuple(int(v) for v in cols[i])
            ch = ASCII_CHARS[i % len(ASCII_CHARS)]
            cv2.putText(
                canvas, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1
            )
    else:
        # วาดแบบจุดเรืองแสงเนียนๆ
        for i in range(len(sx)):
            x, y = sx[i], sy[i]
            canvas[y, x] = np.maximum(canvas[y, x], cols[i])

    # ใส่เอฟเฟกต์ Glow / Bloom 2 ชั้น
    glow_tight = cv2.GaussianBlur(canvas, (0, 0), 3)
    glow_wide = cv2.GaussianBlur(canvas, (0, 0), 14)
    out = canvas + glow_tight * 0.9 + glow_wide * 0.65

    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    t = 0.0
    print("กำลังรัน... กดปุ่ม 'q' เพื่อออก")
    while True:
        frame = render_frame(t)
        cv2.imshow("Glowing Lily - Code Art", frame)
        if cv2.waitKey(16) & 0xFF == ord("q"):
            break
        t += 0.03
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
