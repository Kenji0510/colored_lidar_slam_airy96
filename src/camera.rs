use nalgebra::{Matrix2, Matrix3, Matrix4, Point3, Rotation3, SMatrix, Vector2, Vector3};
use rayon::prelude::*;

use crate::types::ColoredPoint;

// 画像の縦横それぞれ、中央75%だけを着色に使用する
const COLOR_IMAGE_KEEP_RATIO: f64 = 0.75;

/// LiDAR座標の点をカメラ座標へ変換する行列。
/// camera_position_in_lidar_m は、LiDARから見たカメラ原点位置。
pub fn build_camera_from_lidar(
    camera_position_in_lidar_m: Vector3<f64>,
    roll_deg: f64,
    pitch_deg: f64,
    yaw_deg: f64,
) -> Matrix4<f64> {
    // LiDAR(x前・y左・z上) → カメラ(x右・y下・z前) の標準的な軸変換。
    // x_cam = -y_lidar, y_cam = -z_lidar, z_cam = x_lidar (画像の反転なし)
    let r_nominal = Matrix3::<f64>::new(0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0);

    let camera_mount = Rotation3::from_euler_angles(
        roll_deg.to_radians(),
        pitch_deg.to_radians(),
        yaw_deg.to_radians(),
    );

    let rotation = r_nominal * camera_mount.inverse().matrix();

    // p_camera = rotation * (p_lidar - camera_position)
    let translation = -(rotation * camera_position_in_lidar_m);

    let mut transform = Matrix4::<f64>::identity();
    transform.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
    transform
        .fixed_view_mut::<3, 1>(0, 3)
        .copy_from(&translation);

    transform
}

/// Brown-Conrady distortion and its analytic derivative in normalized coordinates.
fn distort_with_jacobian(x: f64, y: f64, d: [f64; 5]) -> (Vector2<f64>, Matrix2<f64>) {
    let [k1, k2, p1, p2, k3] = d;
    let r2 = x * x + y * y;
    let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    let slope = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2;
    let rx = 2.0 * x * slope;
    let ry = 2.0 * y * slope;
    let distorted = Vector2::new(
        x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
        y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
    );
    let jacobian = Matrix2::new(
        radial + x * rx + 2.0 * p1 * y + 6.0 * p2 * x,
        x * ry + 2.0 * p1 * x + 2.0 * p2 * y,
        y * rx + 2.0 * p1 * x + 2.0 * p2 * y,
        radial + y * ry + 6.0 * p1 * y + 2.0 * p2 * x,
    );
    (distorted, jacobian)
}

/// Subpixel projection for direct alignment. This does not apply the RGB
/// central-75% crop: callers validate the entire patch against image bounds.
pub fn project_camera_point_subpixel(
    point: &Point3<f64>,
    camera: &CameraIntrinsics,
) -> Option<(Vector2<f64>, SMatrix<f64, 2, 3>)> {
    if !point.coords.iter().all(|v| v.is_finite()) || point.z <= 1e-6 {
        return None;
    }
    let z_inv = 1.0 / point.z;
    let x = point.x * z_inv;
    let y = point.y * z_inv;
    let (d, jd) = distort_with_jacobian(x, y, camera.distortion);
    let pixel = Vector2::new(camera.fx * d.x + camera.cx, camera.fy * d.y + camera.cy);
    let normalized_jacobian =
        SMatrix::<f64, 2, 3>::new(z_inv, 0.0, -x * z_inv, 0.0, z_inv, -y * z_inv);
    let projection_jacobian =
        Matrix2::new(camera.fx, 0.0, 0.0, camera.fy) * jd * normalized_jacobian;
    (pixel
        .iter()
        .chain(projection_jacobian.iter())
        .all(|v| v.is_finite()))
    .then_some((pixel, projection_jacobian))
}

/// Invert Brown-Conrady distortion, then place the pixel at optical-axis depth Z.
/// Used for the constant-depth approximation of the 9x9 reference patch.
pub fn unproject_pixel_at_depth(
    pixel: &Vector2<f64>,
    depth: f64,
    camera: &CameraIntrinsics,
) -> Option<Point3<f64>> {
    if !depth.is_finite() || depth <= 1e-6 || camera.fx <= 0.0 || camera.fy <= 0.0 {
        return None;
    }
    let target = Vector2::new(
        (pixel.x - camera.cx) / camera.fx,
        (pixel.y - camera.cy) / camera.fy,
    );
    let mut xy = target;
    for _ in 0..15 {
        let (distorted, jacobian) = distort_with_jacobian(xy.x, xy.y, camera.distortion);
        let residual = distorted - target;
        if residual.norm_squared() < 1e-24 {
            break;
        }
        xy -= jacobian.try_inverse()? * residual;
        if !xy.iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    let (distorted, _) = distort_with_jacobian(xy.x, xy.y, camera.distortion);
    if (distorted - target).norm() > 1e-8 {
        return None;
    }
    Some(Point3::new(xy.x * depth, xy.y * depth, depth))
}

#[derive(Debug, Clone)]
pub struct CameraIntrinsics {
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    // [k1, k2, p1, p2, k3]
    pub distortion: [f64; 5],
}

/// カメラ 1 台の内部パラメータ（キャリブレーションした画像サイズでの値）。
///
/// 同じ縦横比で縮小・拡大した画像（例: 1920×1200 で求めた値を 960×600 の画像に）にも使える。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraCalibration {
    /// キャリブレーションに使った画像の大きさ [px]。
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// [k1, k2, p1, p2, k3]
    pub distortion: [f64; 5],
}

/// Arducam AR0234 USB カメラ（1920×1200）のキャリブレーション値（従来の 1 台構成の値）。
pub const AR0234_CALIBRATION: CameraCalibration = CameraCalibration {
    width: 1920,
    height: 1200,
    fx: 1175.01946,
    fy: 1177.56737,
    cx: 939.43935,
    cy: 627.06837,
    distortion: [-0.136349, 0.028462, -0.002188, 0.001479, 0.0],
};

/// 1280×960 で撮影するカメラのキャリブレーション値（ROS camera_calibration, plumb_bob）。
///
/// 画像は歪み補正せずに使うので、`projection_matrix`（補正後の画像用）ではなく
/// `camera_matrix` と `distortion_coefficients` の値を使う。
pub const CAMERA_1280X960_CALIBRATION: CameraCalibration = CameraCalibration {
    width: 1280,
    height: 960,
    fx: 844.57714,
    fy: 847.05978,
    cx: 633.22991,
    cy: 502.73775,
    distortion: [0.037822, -0.084339, 0.002106, -0.003248, 0.0],
};

impl CameraCalibration {
    /// `width`×`height` の画像に使う内部パラメータ。縦横比がキャリブレーション時と
    /// 違う画像（切り抜きなど）は扱えないのでエラーにする。
    pub fn intrinsics_for_image_size(
        &self,
        width: u32,
        height: u32,
    ) -> anyhow::Result<CameraIntrinsics> {
        let same_aspect =
            u64::from(width) * u64::from(self.height) == u64::from(height) * u64::from(self.width);
        if width == 0 || height == 0 || self.width == 0 || self.height == 0 || !same_aspect {
            anyhow::bail!(
                "Unsupported image size: {width}x{height} (calibrated for {}x{})",
                self.width,
                self.height
            );
        }
        let scale = f64::from(width) / f64::from(self.width);
        Ok(CameraIntrinsics {
            width,
            height,
            fx: self.fx * scale,
            fy: self.fy * scale,
            cx: self.cx * scale,
            cy: self.cy * scale,
            distortion: self.distortion,
        })
    }
}

impl CameraIntrinsics {
    /// 従来の AR0234 のキャリブレーション値を使う（カメラごとの値は `CameraCalibration`）。
    pub fn for_image_size(width: u32, height: u32) -> anyhow::Result<Self> {
        AR0234_CALIBRATION.intrinsics_for_image_size(width, height)
    }
}

pub fn project_camera_point(point: &Point3<f64>, camera: &CameraIntrinsics) -> Option<(u32, u32)> {
    // 非有限の座標と、カメラの後方・カメラ平面上の点を除外。
    if !point.coords.iter().all(|v| v.is_finite()) || point.z <= 0.0 {
        return None;
    }

    let x = point.x / point.z;
    let y = point.y / point.z;

    let [k1, k2, p1, p2, k3] = camera.distortion;
    let r2 = x * x + y * y;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;

    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);

    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;

    let u = (camera.fx * xd + camera.cx).round();
    let v = (camera.fy * yd + camera.cy).round();

    let width = camera.width as f64;
    let height = camera.height as f64;

    let margin_ratio = (1.0 - COLOR_IMAGE_KEEP_RATIO) * 0.5;
    let margin_x = width * margin_ratio;
    let margin_y = height * margin_ratio;

    if u < margin_x || u >= width - margin_x || v < margin_y || v >= height - margin_y {
        return None;
    }

    Some((u as u32, v as u32))
}

/// 1 点を 1 台のカメラで見たときの色と、光軸からの離れ具合。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelSample {
    pub rgb: [u8; 3],
    /// 光軸からの離れ具合 tan²θ（歪み補正前の正規化座標 x/z, y/z の半径²）。
    /// 小さいほど画像の中央に近い（歪みが小さく、写りが良い）。
    pub off_axis: f64,
}

/// 点を 1 台のカメラの画像に投影し、写った画素の色を返す（`points` と同じ並び）。
///
/// `camera_from_points` は点の座標系 → カメラ座標の変換。画像の中央 75% の外・カメラの
/// 後ろ・非有限の点は None。
pub fn sample_point_colors(
    points: &[Point3<f32>],
    camera_from_points: &Matrix4<f64>,
    camera: &CameraIntrinsics,
    image: &image::RgbImage,
) -> Vec<Option<PixelSample>> {
    points
        .par_iter()
        .map(|point| {
            let camera_point = camera_from_points.transform_point(&point.cast::<f64>());
            let (u, v) = project_camera_point(&camera_point, camera)?;
            let rgb = image.get_pixel_checked(u, v)?.0;
            let x = camera_point.x / camera_point.z;
            let y = camera_point.y / camera_point.z;
            Some(PixelSample {
                rgb,
                off_axis: x * x + y * y,
            })
        })
        .collect()
}

/// 複数のカメラの色から、点ごとに 1 台を選ぶ。
///
/// `per_camera[k]` はカメラ k の `sample_point_colors` の結果（画像がなければ None）。
/// `accept(k, sample)` を満たす候補のうち、光軸に最も近い（`off_axis` が最小の）カメラの
/// 色を使う。同じ値ならカメラ番号の小さい方。色を混ぜない（重なった範囲でもどちらか一方）。
pub fn pick_point_colors<F>(
    per_camera: &[Option<Vec<Option<PixelSample>>>],
    point_count: usize,
    accept: F,
) -> Vec<Option<[u8; 3]>>
where
    F: Fn(usize, &PixelSample) -> bool + Sync,
{
    for samples in per_camera.iter().flatten() {
        assert_eq!(
            samples.len(),
            point_count,
            "the camera samples must be in the same order as the points"
        );
    }
    (0..point_count)
        .into_par_iter()
        .map(|index| {
            per_camera
                .iter()
                .enumerate()
                .filter_map(|(camera, samples)| {
                    let sample = samples.as_ref()?[index]?;
                    accept(camera, &sample).then_some(sample)
                })
                .min_by(|a, b| a.off_axis.total_cmp(&b.off_axis))
                .map(|sample| sample.rgb)
        })
        .collect()
}

/// 点（フレーム開始時刻の LiDAR 座標）をワールド座標へ移し、色を付ける。
///
/// `colors` は `lidar_points` と同じ並び（None なら全点が色なし）。XYZ が非有限の点は除く。
pub fn colorize_world_points(
    lidar_points: &[Point3<f32>],
    world_from_lidar_start: &Matrix4<f64>,
    colors: Option<&[Option<[u8; 3]>]>,
) -> anyhow::Result<Vec<ColoredPoint>> {
    if let Some(colors) = colors {
        anyhow::ensure!(
            lidar_points.len() == colors.len(),
            "Point/color count mismatch: {} vs {}",
            lidar_points.len(),
            colors.len(),
        );
    }

    let points = lidar_points
        .iter()
        .enumerate()
        .filter_map(|(index, point)| {
            let position = world_from_lidar_start
                .transform_point(&point.cast::<f64>())
                .cast::<f32>();

            // XYZが非有限の点だけ除外する。
            if !position.coords.iter().all(|v| v.is_finite()) {
                return None;
            }

            let rgb = colors.and_then(|colors| colors[index]);
            Some(ColoredPoint { position, rgb })
        })
        .collect();

    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_scales_to_half_size_and_rejects_other_aspect_ratios() {
        let full = AR0234_CALIBRATION
            .intrinsics_for_image_size(1920, 1200)
            .unwrap();
        let half = AR0234_CALIBRATION
            .intrinsics_for_image_size(960, 600)
            .unwrap();
        assert_eq!(full.fx, AR0234_CALIBRATION.fx);
        assert!((half.fx - AR0234_CALIBRATION.fx * 0.5).abs() < 1e-12);
        assert!((half.cy - AR0234_CALIBRATION.cy * 0.5).abs() < 1e-12);
        assert_eq!(half.distortion, AR0234_CALIBRATION.distortion);
        assert!(
            AR0234_CALIBRATION
                .intrinsics_for_image_size(1920, 1080)
                .is_err()
        );
        assert!(AR0234_CALIBRATION.intrinsics_for_image_size(0, 0).is_err());
        // 従来の関数も同じ値を返す
        let legacy = CameraIntrinsics::for_image_size(960, 600).unwrap();
        assert_eq!(legacy.fx, half.fx);
        assert!(CameraIntrinsics::for_image_size(1280, 720).is_err());
    }

    #[test]
    fn calibration_1280x960_uses_camera_matrix_at_native_size() {
        let k = CAMERA_1280X960_CALIBRATION
            .intrinsics_for_image_size(1280, 960)
            .unwrap();
        assert_eq!((k.width, k.height), (1280, 960));
        assert_eq!((k.fx, k.fy, k.cx, k.cy), (844.57714, 847.05978, 633.22991, 502.73775));
        assert_eq!(k.distortion, [0.037822, -0.084339, 0.002106, -0.003248, 0.0]);
        // 光軸上の点は主点に写る
        let (u, v) = project_camera_point(&Point3::new(0.0, 0.0, 2.0), &k).unwrap();
        assert_eq!((u, v), (633, 503));
        // 16:10 の画像は扱えない
        assert!(
            CAMERA_1280X960_CALIBRATION
                .intrinsics_for_image_size(1920, 1200)
                .is_err()
        );
    }

    /// camera1（正面から見て左＝機体の右）: 外向き 30°（−Y 側）・上向き 30°。
    /// camera2（正面から見て右＝機体の左）: 外向き 30°（+Y 側）・上向き 27°。
    #[test]
    fn mount_angles_point_each_camera_outward_and_upward() {
        let optical_axis_in_lidar = |pitch: f64, yaw: f64| {
            let camera_from_lidar = build_camera_from_lidar(Vector3::zeros(), 0.0, pitch, yaw);
            let rotation: Matrix3<f64> = camera_from_lidar.fixed_view::<3, 3>(0, 0).into_owned();
            // カメラの z 軸（光軸）を LiDAR 座標で表す
            rotation.transpose() * Vector3::z()
        };
        let left = optical_axis_in_lidar(-30.0, -30.0);
        assert!(
            (left - Vector3::new(0.75, -0.4330127, 0.5)).norm() < 1e-6,
            "{left}"
        );
        let right = optical_axis_in_lidar(-27.0, 30.0);
        assert!(
            (right - Vector3::new(0.7716, 0.4455, 0.4540)).norm() < 1e-3,
            "{right}"
        );

        // 画像の右（カメラ x）は水平のまま（ロール 0）、画像の下（カメラ y）は下向き
        let camera_from_lidar = build_camera_from_lidar(Vector3::zeros(), 0.0, -30.0, -30.0);
        let rotation: Matrix3<f64> = camera_from_lidar.fixed_view::<3, 3>(0, 0).into_owned();
        let image_right = rotation.transpose() * Vector3::x();
        let image_down = rotation.transpose() * Vector3::y();
        assert!(image_right.z.abs() < 1e-12);
        assert!(image_down.z < 0.0);
    }

    #[test]
    fn camera_position_is_the_origin_of_the_camera_frame() {
        let position = Vector3::new(0.020, -0.067, 0.0553);
        let camera_from_lidar = build_camera_from_lidar(position, 0.0, -30.0, -30.0);
        let origin = camera_from_lidar.transform_point(&Point3::from(position));
        assert!(origin.coords.norm() < 1e-12);
    }

    #[test]
    fn colors_come_from_the_camera_closest_to_its_optical_axis() {
        let sample = |value: u8, off_axis: f64| {
            Some(PixelSample {
                rgb: [value; 3],
                off_axis,
            })
        };
        let per_camera = vec![
            Some(vec![
                sample(10, 0.30),
                sample(11, 0.01),
                None,
                sample(13, 0.2),
            ]),
            None,
            Some(vec![
                sample(20, 0.10),
                sample(21, 0.50),
                sample(22, 0.4),
                sample(250, 0.1),
            ]),
        ];
        let all = pick_point_colors(&per_camera, 4, |_, _| true);
        assert_eq!(
            all,
            vec![Some([20; 3]), Some([11; 3]), Some([22; 3]), Some([250; 3])]
        );

        // 受け付けない候補（ここでは白飛び）は飛ばして、次に良いカメラを使う
        let unsaturated = pick_point_colors(&per_camera, 4, |_, s| s.rgb.iter().all(|&v| v < 250));
        assert_eq!(unsaturated[3], Some([13; 3]));
        // カメラ単位で除外できる
        let only_first = pick_point_colors(&per_camera, 4, |camera, _| camera == 0);
        assert_eq!(
            only_first,
            vec![Some([10; 3]), Some([11; 3]), None, Some([13; 3])]
        );
    }

    #[test]
    fn sampled_colors_follow_the_point_order_and_skip_points_out_of_view() {
        let camera = CameraIntrinsics {
            width: 320,
            height: 240,
            fx: 200.0,
            fy: 200.0,
            cx: 160.0,
            cy: 120.0,
            distortion: [0.0; 5],
        };
        let mut image = image::RgbImage::new(320, 240);
        image.put_pixel(160, 120, image::Rgb([1, 2, 3]));
        image.put_pixel(200, 120, image::Rgb([4, 5, 6]));
        let points = [
            Point3::new(0.0f32, 0.0, 5.0), // 中心
            Point3::new(0.0, 0.0, -5.0),   // 後ろ
            Point3::new(1.0, 0.0, 5.0),    // u = 200
            Point3::new(100.0, 0.0, 5.0),  // 画像の外
        ];
        let samples = sample_point_colors(&points, &Matrix4::identity(), &camera, &image);
        assert_eq!(samples[0].unwrap().rgb, [1, 2, 3]);
        assert_eq!(samples[0].unwrap().off_axis, 0.0);
        assert!(samples[1].is_none());
        assert_eq!(samples[2].unwrap().rgb, [4, 5, 6]);
        assert!((samples[2].unwrap().off_axis - 0.04).abs() < 1e-12);
        assert!(samples[3].is_none());
    }
}
