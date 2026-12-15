use anyhow::{Result, bail};
use nalgebra::{Matrix3, Matrix4, Point3, Quaternion, UnitQuaternion, Vector3};
use colored_lidar_slam_airy96::{
    camera::{
        CAMERA_1280X960_CALIBRATION, CameraCalibration, CameraIntrinsics, PixelSample,
        build_camera_from_lidar, colorize_world_points, pick_point_colors, sample_point_colors,
    },
    color_selection::{
        CameraMotion, ColorSelectionConfig, FrameColorInput, camera_motion_at,
        merge_color_observations, select_frame_colors,
    },
    dense_color_map::{DenseColorMap, DenseColorMapConfig},
    deskew_points::deskew_points,
    eskf::{
        Eskf, EskfConfig, ImuModel, ImuNoise, InitialStd, NavState, STANDARD_GRAVITY_MPS2,
        StaticInitConfig, StaticInitError, estimate_moving_init, estimate_static_init,
    },
    file_handler::{
        find_nearest_image_frame, load_image_meta, load_imu_data, load_pcd_files, load_pcd_xyzit,
        load_rgb_image, save_pcd_xyz, save_pcd_xyzrgb, save_pcd_xyzrgb_frame,
    },
    find_nearest_points::pickup_valid_source_points,
    icp::{
        Vector6f, build_robust_point_to_plane_system, compute_rmse, compute_robust_cost,
        solve_icp_delta_observable,
    },
    predict_pose_by_imu::{align_imu_timestamps, build_rotation_trajectory},
    types::{
        CameraFrameLog, ColoringLog, CurrentFrameInfo, FrameLog, FrameRegistrationResult,
        FrameTiming, IMU, ImageFrameMetadata, ImageRegistrationResult, LidarRegistrationResult,
        PointXYZ, PointXYZRGB, RegistrationPose, SLAMMap, VisualAlignmentLog,
    },
    visual_alignment::{VisualAligner, VisualAlignmentConfig, VisualFrame},
    voxel_map::{
        ColorObservation, LOCALMap, LocalMapConfig, SurfaceFilterConfig, SurfaceStatus,
        WorldMapUpdateFilterConfig,
    },
    voxelization::{
        voxel_downsample_colored_points, voxel_downsample_points,
        voxel_downsample_points_and_maps_dual,
    },
};
use image::RgbImage;
use std::{
    ffi::OsString,
    time::{Duration, Instant},
};

// ===========================================================================
// 入力・出力のパス（データセットごとにここを書き換える）
// ===========================================================================

/// Airy-96 の点群（cloud_<N>.pcd が並ぶディレクトリ）。
/// rslidar_sdk の出力そのまま（追加の座標変換なし）を前提とする:
/// 原点は Airy-96 の台座中心、x はコネクタの反対側、y は左、z はドーム方向。
const PCD_DIR: &str = "/mnt/nas02/airy96/12142026/01/airy/pcd";
/// Airy-96 内蔵 IMU のデータ（JSON）。
const IMU_FILE: &str = "/mnt/nas02/airy96/12142026/01/airy/imu/imu_data.json";
/// 結果の保存先: `<SAVE_ROOT_DIR>/<OUTPUT_NAME>`（`--output-tag` を付けると
/// `<SAVE_ROOT_DIR>/<OUTPUT_NAME>_<tag>`）。
const SAVE_ROOT_DIR: &str = "data/output/12142026";
const OUTPUT_NAME: &str = "airy96_2cam";

// ===========================================================================
// カメラ（入力のパス・取り付け位置と向き・内部パラメータ）
// ===========================================================================

/// カメラ 1 台分の設定。
struct CameraSetup {
    /// ログと出力での名前。
    name: &'static str,
    /// 画像ファイルのあるディレクトリ（`frames_json` の file_name はここからの相対パス）。
    image_dir: &'static str,
    /// 画像のメタデータ（時刻とファイル名の一覧）。
    frames_json: &'static str,
    /// LiDAR 座標で見たレンズ中心の位置 [m]。z は台座中心（点群の原点）からの高さ。
    position_in_lidar_m: [f64; 3],
    /// 取り付けの向き [deg]。光軸が LiDAR の +x を向いた状態から、yaw → pitch → roll の順に回す
    /// （`build_camera_from_lidar`）。yaw は正で左（+y）、pitch は負で上を向く。
    roll_deg: f64,
    pitch_deg: f64,
    yaw_deg: f64,
    /// 内部パラメータ（キャリブレーションした画像サイズでの値）。
    calibration: CameraCalibration,
}

/// Airy-96 のレーザー光学中心の高さ（台座中心からの z）[m]。rs_driver の RZ と同じ値。
const AIRY96_OPTICAL_CENTER_HEIGHT_M: f64 = 0.04532;

/// カメラの並び。画像位置合わせはこの順に 1 台ずつ行う。
/// 左右はリグを正面（カメラ側）から見たときの向き。位置と角度は手計測の初期値。
const CAMERAS: [CameraSetup; 2] = [
    // camera1: 正面から見て左（機体の右 = −y 側）。外向き 30°・上向き 30°。
    // レンズ中心: 前 2.0 cm、右 6.7 cm、レーザー中心の 1 cm 上。
    // 値を 0 に近づける（プラス方向に足す）と、色が下にずれます。
    // 色を右にずらすには、2台とも yaw をマイナス方向に動かします。
    CameraSetup {
        name: "camera1",
        image_dir: "/mnt/nas02/airy96/12142026/01/camera1",
        frames_json: "/mnt/nas02/airy96/12142026/01/camera1/frames.json",
        position_in_lidar_m: [0.020, -0.067, AIRY96_OPTICAL_CENTER_HEIGHT_M + 0.010],
        roll_deg: 0.0,
        pitch_deg: -24.0,
        yaw_deg: -31.7,
        // 1280×960 のキャリブレーション値（camera_matrix + plumb_bob 歪み）。
        calibration: CAMERA_1280X960_CALIBRATION,
    },
    // camera2: 正面から見て右（機体の左 = +y 側）。外向き 30°・上向き 27°。
    // レンズ中心: 前 2.0 cm、左 7.0 cm、レーザー中心の 1 cm 上。
    CameraSetup {
        name: "camera2",
        image_dir: "/mnt/nas02/airy96/12142026/01/camera2",
        frames_json: "/mnt/nas02/airy96/12142026/01/camera2/frames.json",
        position_in_lidar_m: [0.020, 0.070, AIRY96_OPTICAL_CENTER_HEIGHT_M + 0.010],
        roll_deg: 0.0,
        pitch_deg: -23.0,
        yaw_deg: 34.0,
        // 1280×960 のキャリブレーション値（camera_matrix + plumb_bob 歪み）。
        calibration: CAMERA_1280X960_CALIBRATION,
    },
];

impl CameraSetup {
    fn camera_from_lidar(&self) -> Matrix4<f64> {
        let [x, y, z] = self.position_in_lidar_m;
        build_camera_from_lidar(
            Vector3::new(x, y, z),
            self.roll_deg,
            self.pitch_deg,
            self.yaw_deg,
        )
    }
}

/// 画像タイムスタンプに足す時刻オフセットの既定値 [s]（全カメラ共通）。
/// FAST-LIVO2 の `time_offset/img_time_offset` と同じく、画像ヘッダ時刻 + offset を
/// LiDAR/IMU 時刻系での撮像時刻とみなす。
const DEFAULT_IMAGE_TIME_OFFSET_SEC: f64 = 0.1;
/// 誤入力（ms を秒として渡す等）を弾くための上限 [s]。
const MAX_ABS_IMAGE_TIME_OFFSET_SEC: f64 = 1.0;

#[derive(Debug, Clone, PartialEq)]
struct RunOptions {
    visual_alignment_enabled: bool,
    /// 画像タイムスタンプに足す時刻オフセット [s]（全カメラ共通）。
    image_time_offset_sec: f64,
    /// 出力先を `<SAVE_ROOT_DIR>/<OUTPUT_NAME>_<tag>` に分ける（比較実行で上書きしないため）。
    output_tag: Option<String>,
}

enum CommandLineAction {
    Run(RunOptions),
    Help,
}

fn parse_image_time_offset(value: &str) -> Result<f64> {
    let offset: f64 = value
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("--image-time-offset requires seconds, e.g. 0.1 or -0.02"))?;
    if !offset.is_finite() || offset.abs() > MAX_ABS_IMAGE_TIME_OFFSET_SEC {
        bail!(
            "--image-time-offset must be finite and within ±{MAX_ABS_IMAGE_TIME_OFFSET_SEC} s \
             (got {value})"
        );
    }
    Ok(offset)
}

fn parse_output_tag(value: &str) -> Result<String> {
    let valid = !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'));
    if !valid || value.starts_with('.') {
        bail!("--output-tag must be non-empty and use only [A-Za-z0-9._+-] (got '{value}')");
    }
    Ok(value.to_string())
}

fn parse_command_line<I>(args: I) -> Result<CommandLineAction>
where
    I: IntoIterator<Item = OsString>,
{
    let mut visual_alignment_enabled = true;
    let mut image_time_offset_sec = DEFAULT_IMAGE_TIME_OFFSET_SEC;
    let mut output_tag = None;
    let mut args = args.into_iter();
    let next_value = |args: &mut I::IntoIter, name: &str| -> Result<String> {
        args.next()
            .ok_or_else(|| anyhow::anyhow!("{name} requires a value"))?
            .into_string()
            .map_err(|_| anyhow::anyhow!("{name} value must be valid UTF-8"))
    };

    while let Some(argument) = args.next() {
        let argument = argument
            .into_string()
            .map_err(|_| anyhow::anyhow!("command-line arguments must be valid UTF-8"))?;

        match argument.as_str() {
            "-h" | "--help" => return Ok(CommandLineAction::Help),
            "--no-visual-alignment" => visual_alignment_enabled = false,
            "--image-time-offset" => {
                let value = next_value(&mut args, "--image-time-offset")?;
                image_time_offset_sec = parse_image_time_offset(&value)?;
            }
            _ if argument.starts_with("--image-time-offset=") => {
                image_time_offset_sec =
                    parse_image_time_offset(&argument["--image-time-offset=".len()..])?;
            }
            "--output-tag" => {
                output_tag = Some(parse_output_tag(&next_value(&mut args, "--output-tag")?)?);
            }
            _ if argument.starts_with("--output-tag=") => {
                output_tag = Some(parse_output_tag(&argument["--output-tag=".len()..])?);
            }
            _ => bail!("unknown argument '{argument}'; use --help for usage"),
        }
    }

    Ok(CommandLineAction::Run(RunOptions {
        visual_alignment_enabled,
        image_time_offset_sec,
        output_tag,
    }))
}

fn print_usage() {
    println!(
        "Usage: colored_lidar_slam_airy96 [--no-visual-alignment] [--image-time-offset <sec>] \
         [--output-tag <name>]"
    );
    println!(
        "  Input paths (PCD_DIR, IMU_FILE, CAMERAS) and the output root are set in src/main.rs"
    );
    println!("  --no-visual-alignment  Disable the keyframe-based 9x9 visual ESIKF update");
    println!(
        "  --image-time-offset <sec>  Add this offset to every image timestamp of every camera \
         before image selection, coloring and visual alignment \
         (default: {DEFAULT_IMAGE_TIME_OFFSET_SEC:+} s)"
    );
    println!(
        "  --output-tag <name>  Save results under <output>/{OUTPUT_NAME}_<name> instead of \
         {OUTPUT_NAME}"
    );
}

// 点群の距離の範囲 [m]。0.5 m 未満は捨てる: カメラは Airy-96 から約 7 cm の位置で、
// レーザー中心より上にあり視野（仰角 0〜90°）に入るので、リグ自身を写した点を除く。
// Airy-96 の測距は最大 60 m なので、上限は実質かからない。
const MIN_DIST: f32 = 0.5;
const MAX_DIST: f32 = 200.0;

// Airy-96内蔵IMU座標からAiry-96 LiDAR座標への外部回転。
// Quaternion (x, y, z, w): -0.705437, 0.708767, -0.00246579, 0.00097028
// Translation (x, y, z)  : 0.00425, 0.00418, -0.00446  [m]
const IMU_TO_AIRY96_QUAT_X: f64 = -0.705437;
const IMU_TO_AIRY96_QUAT_Y: f64 = 0.708767;
const IMU_TO_AIRY96_QUAT_Z: f64 = -0.00246579;
const IMU_TO_AIRY96_QUAT_W: f64 = 0.00097028;
/// IMU原点をAiry-96座標で表した位置 [m]（ESKF のレバーアーム）。従来どおり 0 とする
/// （上の Translation は数 mm なので使っていない。使う場合はここに入れる）。
const IMU_ORIGIN_IN_AIRY96_M: [f64; 3] = [0.0, 0.0, 0.0];

// Keep enough spatial support in each local-map cell for stable pose estimation;
// the stricter filters below are used to keep wall/ground boundary points out of
// the global map. (Values carried over from the previous single-LiDAR setup.)
const DOWNSAMPLE_VOXEL_SIZE: f32 = 0.25; // m
const LOCAL_MAP_VOXEL_SIZE: f32 = 0.25; // m
const GLOBAL_MAP_VOXEL_SIZE: f32 = 0.025; // m
/// フレームごとに保存する色付き点群のボクセルサイズ（GlobalMap と同じ解像度）。
const FRAME_COLORED_CLOUD_VOXEL_SIZE: f32 = GLOBAL_MAP_VOXEL_SIZE; // m
/// フレームごとの色付き点群の保存先（save_dir からの相対パス）。
const FRAME_COLORED_CLOUD_SUBDIR: &str = "frames";
// GlobalMap のブロック索引の一辺 [m]（画像キーフレームの視覚点選びで、視野内のブロック
// だけを調べるのに使う。選ばれる点は変わらず、速さだけが変わる）。
const GLOBAL_MAP_BLOCK_INDEX_SIZE_M: f32 = 1.0;
// このセンサー構成では、走行全体で 1 フレームあたり約 1800 個の GlobalMap
// voxel が増える。入力フレーム数から最終容量を先に確保し、実行途中の巨大な
// HashMap 再配置（数百 ms のスパイク）を避ける。
const GLOBAL_MAP_EXPECTED_NEW_VOXELS_PER_FRAME: usize = 6000;

const LOCAL_KNN_K: usize = 5;
const GLOBAL_KNN_K: usize = 5;
// 1.0 m cells x 3 cells gives a 3.0 m search radius.
const SEARCH_RANGE: i32 = 3;
const MAX_DIST_FACTOR: f32 = 3.0;
// k近傍点が推定平面から離れてよい最大距離 [m]
const LOCAL_PLANE_POINT_DISTANCE_THRESHOLD_M: f32 = 0.25;
const GLOBAL_PLANE_POINT_DISTANCE_THRESHOLD_M: f32 = 0.20;
const LOCAL_SOURCE_PLANE_SCORE_THRESHOLD: f32 = 0.85;
const GLOBAL_SOURCE_PLANE_SCORE_THRESHOLD: f32 = 0.75;
// Source点と推定平面との最大距離 [m]
const GLOBAL_SOURCE_TO_PLANE_MAX_DISTANCE_M: f32 = 0.08;
// Wall/ground edges tend to form line-like or mixed neighborhoods. Reject them
// during global-map insertion, while retaining sparse Mid-70 observations.
const GLOBAL_MIN_PLANARITY: f32 = 0.10;

// Global map の累積点から局所平面を確定するための遅延・5x5x5 RANSAC/PCA 設定。
// 成熟平面を後続フレームの挿入ゲートに使うため、従来の30フレームより早く確定する。
const SURFACE_CLASSIFICATION_DELAY_FRAMES: u64 = 5;
const SURFACE_NEIGHBOR_RADIUS_VOXELS: i32 = 2;
const SURFACE_MIN_NEIGHBORS: usize = 10;
const SURFACE_MIN_RANSAC_INLIERS: usize = 8;
const SURFACE_MIN_CENTER_OBSERVED_FRAMES: u64 = 2;
const SURFACE_RANSAC_ITERATIONS: usize = 48;
const SURFACE_RANSAC_CONFIDENCE: f64 = 0.999;
const SURFACE_RANSAC_MIN_ITERATIONS: usize = 8;
const SURFACE_RANSAC_INLIER_DISTANCE_M: f32 = 0.025;
const SURFACE_MIN_INLIER_RATIO: f32 = 0.50;
const SURFACE_MIN_PLANARITY: f32 = 0.20;
const SURFACE_MAX_VARIATION: f32 = 0.04;
const SURFACE_MAX_PCA_RMSE_M: f32 = 0.025;
const SURFACE_MAX_CENTER_DISTANCE_M: f32 = 0.025;

// 成熟した GlobalMap 平面に対する新規観測の更新ゲート。
// 2 cm以内は同一面として平面へ射影し、2～10 cmは二重壁候補として保留する。
const WORLD_UPDATE_PLANE_SEARCH_RADIUS_VOXELS: i32 = 2;
const WORLD_UPDATE_MIN_MATURE_OBSERVED_FRAMES: u64 = 3;
const WORLD_UPDATE_ACCEPT_DISTANCE_M: f32 = 0.020;
const WORLD_UPDATE_PENDING_DISTANCE_M: f32 = 0.10;
const WORLD_UPDATE_PENDING_MAX_AGE_FRAMES: u64 = 30;

const ICP_ITERATIONS: usize = 8;
const ICP_HUBER_DELTA_M: f32 = 0.08;
const ICP_MIN_CORRESPONDENCES: usize = 100;
const ICP_MIN_CORRESPONDENCE_RATIO: f32 = 0.05;
const ICP_MIN_OBSERVABLE_RANK: usize = 3;
const ICP_RELATIVE_EIGENVALUE_THRESHOLD: f32 = 0.02;
const ICP_DAMPING: f32 = 1e-6;
const ICP_MAX_FINAL_RMSE_M: f32 = 0.15;
// Limits apply to the ICP correction relative to the IMU prediction, not to
// the vehicle's total frame-to-frame motion.
const ICP_MAX_TRANSLATION_CORRECTION_M: f32 = 0.10;
const ICP_MAX_ROTATION_CORRECTION_DEG: f32 = 2.0;
const ICP_RMSE_CHANGE_THRESHOLD_M: f32 = 1e-4;
const ICP_TRANSLATION_DELTA_THRESHOLD_M: f32 = 0.001;
const ICP_ROTATION_DELTA_THRESHOLD_DEG: f32 = 0.01;
const LOCAL_SOURCE_TO_PLANE_MAX_DISTANCE_M: f32 = 0.15;
const LOCAL_MIN_PLANARITY: f32 = 0.10;
// If normal matching fails after a large IMU Z drift, retry once with a wider
// neighborhood and looser source-to-plane gates. Only the world-Z component of
// this coarse solve is applied; normal ICP must then validate and refine it.
const ICP_VERTICAL_RECOVERY_SEARCH_RANGE: i32 = 6;
const ICP_VERTICAL_RECOVERY_MAX_DIST_FACTOR: f32 = 6.0;
const ICP_VERTICAL_RECOVERY_SOURCE_PLANE_SCORE_THRESHOLD: f32 = 0.0;
const ICP_VERTICAL_RECOVERY_SOURCE_TO_PLANE_MAX_DISTANCE_M: f32 = 0.60;
const ICP_VERTICAL_RECOVERY_MAX_TRANSLATION_CORRECTION_M: f32 = 0.60;
const MIN_IMU_SAMPLES_PER_POINT_CLOUD_FRAME: usize = 5;

const MAX_DIST_FOR_VOXEL_MAP: f32 = 150.0;

// --- GlobalMap の色付け（ベストビュー方式、color_selection.rs） ---
// 画像時刻のカメラ角速度は、この幅（±）の IMU の平均で求める [s]。
const CAMERA_MOTION_HALF_WINDOW_S: f64 = 0.005;

// --- 最終の色付き点群（リアルタイム表示と同じ細かさ、dense_color_map.rs） ---
// フレームごとの色付き点群（frames/cloud_N.pcd と同じ点）を貯めておき、最後に区画ごとに
// 連続したフレームの窓（1 回の訪問）を 1 つ選んで、その点だけを出力する（周回を混ぜない）。
// 選ぶのは、その区画に入る点が最も多い（＝最も細かく写った）訪問。
const DENSE_COLOR_TILE_SIZE_M: f32 = 0.5;
const DENSE_COLOR_VISIT_WINDOW_FRAMES: u32 = 20;
// 一番良い訪問で点のなかったセルだけ、2 番目以降の訪問で埋める（1 なら埋めない）。
const DENSE_COLOR_MAX_VISITS_PER_TILE: usize = 3;
// ブレすぎと判定されたフレーム（color_selection の too_blurry）の点は貯めない。
const DENSE_COLOR_SKIP_BLURRY_FRAMES: bool = true;
// 点ごとのフレーム番号を入れた確認用のファイルも保存する。
const DENSE_COLOR_SAVE_FRAME_INDEX: bool = true;

// --- ESKF ---
// IMU ノイズ密度。データシート値（例: BMI088 はジャイロ約 2.4e-4 rad/s/√Hz、
// 加速度約 1.7e-3 m/s²/√Hz）に、車体振動などの余裕として 5〜10 倍を掛けた値から始める。
const IMU_GYRO_NOISE_DENSITY: f64 = 2.0e-3; // rad/s/√Hz
const IMU_ACCEL_NOISE_DENSITY: f64 = 2.0e-2; // m/s²/√Hz
const IMU_GYRO_BIAS_RANDOM_WALK: f64 = 5.0e-5; // rad/s²/√Hz
const IMU_ACCEL_BIAS_RANDOM_WALK: f64 = 5.0e-4; // m/s³/√Hz
// point-to-plane 残差 1点あたりの標準偏差。IMU ノイズとの「比」が挙動を決める。
const LIDAR_POINT_SIGMA_M: f64 = 0.05;
// 初期共分散。加速度バイアスは最初は小さめにして、p・R・v・b_g の安定を優先する。
const INIT_ATTITUDE_STD_DEG: f64 = 0.5;
const INIT_POSITION_STD_M: f64 = 0.01;
const INIT_VELOCITY_STD_MPS: f64 = 0.05;
const INIT_GYRO_BIAS_STD_RADPS: f64 = 0.005;
const INIT_ACCEL_BIAS_STD_MPS2: f64 = 0.02;
// 先頭の静止区間からの初期化（重力方向・ジャイロバイアス）。
const STATIC_INIT_WINDOW_S: f64 = 1.0;
const STATIC_INIT_MIN_SAMPLES: usize = 50;
const STATIC_INIT_MAX_GYRO_STD_RADPS: f64 = 0.02;
const STATIC_INIT_MAX_ACCEL_STD_MPS2: f64 = 0.15;
const STATIC_INIT_NORMALIZE_ACCEL_MAGNITUDE: bool = true;
// 録り始めに動いていて静止判定に通らなかったとき（傾きは `estimate_moving_init` で求める）の
// 初期速度の標準偏差。速度は 0 と置くが、手持ちで 0.2〜0.5 m/s 程度は動いているので広げる。
const MOVING_INIT_VELOCITY_STD_MPS: f64 = 0.5;

fn make_eskf_config() -> EskfConfig {
    EskfConfig {
        imu_noise: ImuNoise {
            gyro_noise_density: IMU_GYRO_NOISE_DENSITY,
            accel_noise_density: IMU_ACCEL_NOISE_DENSITY,
            gyro_bias_random_walk: IMU_GYRO_BIAS_RANDOM_WALK,
            accel_bias_random_walk: IMU_ACCEL_BIAS_RANDOM_WALK,
        },
        initial_std: InitialStd {
            attitude_rad: INIT_ATTITUDE_STD_DEG.to_radians(),
            position_m: INIT_POSITION_STD_M,
            velocity_mps: INIT_VELOCITY_STD_MPS,
            gyro_bias_radps: INIT_GYRO_BIAS_STD_RADPS,
            accel_bias_mps2: INIT_ACCEL_BIAS_STD_MPS2,
        },
        gravity_mps2: STANDARD_GRAVITY_MPS2,
        lidar_point_sigma_m: LIDAR_POINT_SIGMA_M,
    }
}

/// 最初のフレーム開始時刻で ESKF を作る。
///
/// 静止区間が取れれば、重力方向に合わせた初期姿勢（マップの z 軸が真上になる）と
/// ジャイロバイアスで初期化する。取れなければ従来どおり「水平・バイアス 0」とする。
fn initialize_eskf(
    imu_data: &[IMU],
    imu_to_lidar: UnitQuaternion<f64>,
    imu_origin_in_lidar_frame: Vector3<f64>,
    first_frame_start_time: f64,
) -> Eskf {
    let mut config = make_eskf_config();
    // IMU の加速度は g 単位（従来の predict_pose_by_imu と同じ前提）。
    let mut imu_model = ImuModel::new(imu_to_lidar, STANDARD_GRAVITY_MPS2);
    let mut initial_state = NavState::default();

    let static_init_config = StaticInitConfig {
        window_s: STATIC_INIT_WINDOW_S,
        min_samples: STATIC_INIT_MIN_SAMPLES,
        max_gyro_std_radps: STATIC_INIT_MAX_GYRO_STD_RADPS,
        max_accel_std_mps2: STATIC_INIT_MAX_ACCEL_STD_MPS2,
        normalize_accel_magnitude: STATIC_INIT_NORMALIZE_ACCEL_MAGNITUDE,
    };

    match estimate_static_init(
        imu_data,
        &imu_model,
        first_frame_start_time,
        &static_init_config,
        config.gravity_mps2,
    ) {
        Ok(init) => {
            let (roll, pitch, _) = init.rotation.euler_angles();
            log::info!(
                "ESKF static init: samples={}, roll={:.3} deg, pitch={:.3} deg, \
                 gyro_bias=[{:.5}, {:.5}, {:.5}] rad/s, |a|={:.4} m/s^2 \
                 (scale correction {:.5}), gyro_std={:.4}, accel_std={:.4}",
                init.sample_count,
                roll.to_degrees(),
                pitch.to_degrees(),
                init.gyro_bias.x,
                init.gyro_bias.y,
                init.gyro_bias.z,
                init.mean_accel_norm_mps2,
                init.accel_scale_correction,
                init.gyro_std_radps,
                init.accel_std_mps2,
            );
            imu_model.accel_scale *= init.accel_scale_correction;
            initial_state.rot = init.rotation;
            initial_state.bg = init.gyro_bias;
        }
        Err(error @ StaticInitError::NotStatic { .. }) => {
            // 録り始めに動いていた。水平と仮定すると、そのときの傾きがそのまま重力の向きの
            // 誤差になり、速度へ漏れ続ける（約 17° の傾きで暴走した例がある）。
            // ジャイロで向きを揃えた加速度の平均から傾きを求める。
            match estimate_moving_init(
                imu_data,
                &imu_model,
                first_frame_start_time,
                &static_init_config,
                config.gravity_mps2,
            ) {
                Ok(init) => {
                    let (roll, pitch, _) = init.rotation.euler_angles();
                    let tilt = init.up_in_body.z.clamp(-1.0, 1.0).acos();
                    log::warn!(
                        "ESKF static init failed: {error}. The rig was moving at the start, so \
                         the initial tilt was estimated from the gyro-aligned mean accelerometer \
                         over {:.1} s: tilt={:.2} deg (roll={:.2} deg, pitch={:.2} deg), \
                         up in LiDAR=[{:.3}, {:.3}, {:.3}], |mean f|={:.3} m/s^2, \
                         rotated {:.1} deg in the window, samples={}. Expect about 1-3 deg of \
                         tilt error; gyro bias starts at 0 and the initial velocity std is \
                         {MOVING_INIT_VELOCITY_STD_MPS} m/s. Keep the rig still for ~2 s at the \
                         start of a recording for the best initialization.",
                        STATIC_INIT_WINDOW_S,
                        tilt.to_degrees(),
                        roll.to_degrees(),
                        pitch.to_degrees(),
                        init.up_in_body.x,
                        init.up_in_body.y,
                        init.up_in_body.z,
                        init.mean_specific_force_mps2,
                        init.rotation_over_window_rad.to_degrees(),
                        init.sample_count,
                    );
                    initial_state.rot = init.rotation;
                    config.initial_std.velocity_mps = config
                        .initial_std
                        .velocity_mps
                        .max(MOVING_INIT_VELOCITY_STD_MPS);
                }
                Err(moving_error) => {
                    log::warn!(
                        "ESKF static init failed: {error}; the moving-start estimate also \
                         failed ({moving_error}); assuming a level sensor with zero bias \
                         (gravity direction errors will leak into velocity)"
                    );
                }
            }
        }
        Err(error) => {
            log::warn!(
                "ESKF static init failed: {error}; assuming a level sensor with zero bias \
                 (gravity direction errors will leak into velocity)"
            );
        }
    }

    // 状態の原点は IMU 原点。最初の LiDAR 原点がワールド原点に来るようにずらしておく。
    initial_state.pos = initial_state.rot * imu_origin_in_lidar_frame;

    Eskf::new(initial_state, config, imu_model, imu_origin_in_lidar_frame)
}

fn apply_image_time_offset(frames: &mut [ImageFrameMetadata], offset_sec: f64) {
    for frame in frames {
        frame.timestamp_sec += offset_sec;
    }
}

fn count_imu_samples_in_time_range(imu_data: &[IMU], start_time: f64, end_time: f64) -> usize {
    if !start_time.is_finite() || !end_time.is_finite() || start_time > end_time {
        return 0;
    }

    let start_idx = imu_data.partition_point(|sample| sample.timestamp < start_time);
    let end_idx = imu_data.partition_point(|sample| sample.timestamp <= end_time);

    end_idx.saturating_sub(start_idx)
}

/// ログの初期化。既定レベルは info（`RUST_LOG=debug` でフレームごとの詳細、
/// `RUST_LOG=trace` で ICP の反復ごとの値や GlobalMap 平面判定のプロファイルも出る）。
/// 各行の先頭は「起動からの経過時間 [s] とレベル」。このクレート以外のログだけ target を付ける。
fn init_logger() {
    use std::io::Write;

    let start = Instant::now();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format(move |buf, record| {
            let style = buf.default_level_style(record.level());
            let elapsed_s = start.elapsed().as_secs_f64();
            let target = record.target();
            let own_crate = target
                .split("::")
                .next()
                .is_some_and(|root| root == env!("CARGO_CRATE_NAME"));
            if own_crate {
                writeln!(
                    buf,
                    "[{elapsed_s:>9.3}s {style}{:<5}{style:#}] {}",
                    record.level(),
                    record.args()
                )
            } else {
                writeln!(
                    buf,
                    "[{elapsed_s:>9.3}s {style}{:<5}{style:#} {target}] {}",
                    record.level(),
                    record.args()
                )
            }
        })
        .init();
}

/// 単調時計（`Instant::now`）1 回の読み出しにかかる時間 [ns]。
///
/// 仮想マシンで TSC が使えず acpi_pm などの遅いクロックソースになっていると、1 回が数 µs
/// かかる。その場合、数十 µs 以下の区間の計測値は計測自体のコストが大半を占める。
fn measure_clock_read_cost_ns() -> f64 {
    const READS: u32 = 1_000;
    let start = Instant::now();
    for _ in 0..READS {
        std::hint::black_box(Instant::now());
    }
    start.elapsed().as_secs_f64() * 1e9 / f64::from(READS)
}

/// これを超えると、短い区間の計測値に計測コストが目立って混ざる [ns]。
const SLOW_CLOCK_READ_WARN_NS: f64 = 1_000.0;

/// 実行中のカメラ 1 台分の状態。
struct CameraRuntime {
    setup: &'static CameraSetup,
    /// 時刻オフセット適用後の画像の一覧。
    frames: Vec<ImageFrameMetadata>,
    camera_from_lidar: Matrix4<f64>,
    /// 画像位置合わせ（キーフレームはカメラごとに持つ）。
    aligner: VisualAligner,
}

/// 1 フレームで、カメラ 1 台について選んだ画像。
struct CameraFrame {
    metadata: Option<ImageFrameMetadata>,
    /// 画像と、その大きさに合わせた内部パラメータ（画像が選べなければ None）。
    image: Option<(RgbImage, CameraIntrinsics)>,
}

/// 画像時刻のカメラの姿勢と動き（画像位置合わせの後の状態から求める）。
struct CameraImagePose {
    /// 画像時刻の LiDAR 姿勢（ワールド座標）。
    lidar_pose: Matrix4<f64>,
    camera_from_world: Matrix4<f64>,
    /// 画像時刻のカメラの角速度・速度（カメラ座標）。色付けのブレ量の予測に使う。
    motion: Option<CameraMotion>,
}

fn main() -> Result<()> {
    init_logger();

    let RunOptions {
        visual_alignment_enabled,
        image_time_offset_sec,
        output_tag,
    } = match parse_command_line(std::env::args_os().skip(1))? {
        CommandLineAction::Run(options) => options,
        CommandLineAction::Help => {
            print_usage();
            return Ok(());
        }
    };
    let save_dir = match &output_tag {
        Some(tag) => format!("{SAVE_ROOT_DIR}/{OUTPUT_NAME}_{tag}"),
        None => format!("{SAVE_ROOT_DIR}/{OUTPUT_NAME}"),
    };
    let imu_to_lidar = make_imu_to_airy96_rotation();
    let imu_origin_in_lidar_frame = Vector3::from(IMU_ORIGIN_IN_AIRY96_M);
    log::info!("LiDAR=Airy-96, PCD={PCD_DIR}, IMU={IMU_FILE}, output={save_dir}");

    let clock_read_cost_ns = measure_clock_read_cost_ns();
    if clock_read_cost_ns > SLOW_CLOCK_READ_WARN_NS {
        log::warn!(
            "Clock read is slow ({:.2} us per Instant::now, see \
             /sys/devices/system/clocksource/clocksource0/current_clocksource); \
             timings below ~0.1 ms are dominated by measurement overhead",
            clock_read_cost_ns / 1000.0,
        );
    } else {
        log::debug!("Clock read cost: {clock_read_cost_ns:.0} ns per Instant::now");
    }

    // <--- Loading each data --->
    let pcd_files = load_pcd_files(PCD_DIR)?;

    log::info!("Found {} PCD files in {}", pcd_files.len(), PCD_DIR);

    let imu_data = load_imu_data(IMU_FILE)?;
    let imu_data = align_imu_timestamps(&imu_data); // Align IMU timestamps to seconds

    let mut cameras: Vec<CameraRuntime> = Vec::with_capacity(CAMERAS.len());
    for setup in &CAMERAS {
        let mut image_meta = load_image_meta(setup.frames_json)?;
        // 画像ヘッダ時刻 + offset を撮像時刻とみなす。以後の画像選択・色付け・画像位置合わせ・
        // キーフレームはすべてこの補正後の時刻を使う。
        apply_image_time_offset(&mut image_meta.frames, image_time_offset_sec);
        let camera_from_lidar = setup.camera_from_lidar();
        let rotation: Matrix3<f64> = camera_from_lidar.fixed_view::<3, 3>(0, 0).into_owned();
        let optical_axis = rotation.transpose() * Vector3::z();
        log::info!(
            "Camera {}: {} images in {} | position [{:.4}, {:.4}, {:.4}] m, \
             roll/pitch/yaw [{:.1}, {:.1}, {:.1}] deg, optical axis in LiDAR \
             [{:.3}, {:.3}, {:.3}] | image time offset {:+.3} ms",
            setup.name,
            image_meta.frames.len(),
            setup.image_dir,
            setup.position_in_lidar_m[0],
            setup.position_in_lidar_m[1],
            setup.position_in_lidar_m[2],
            setup.roll_deg,
            setup.pitch_deg,
            setup.yaw_deg,
            optical_axis.x,
            optical_axis.y,
            optical_axis.z,
            image_time_offset_sec * 1000.0,
        );
        cameras.push(CameraRuntime {
            setup,
            frames: image_meta.frames,
            camera_from_lidar,
            aligner: VisualAligner::new(VisualAlignmentConfig::default()),
        });
    }
    // <--- Loading each data --->

    // <--- Initialize current frame info --->
    // current_frame_info は ESKF の状態から毎フレーム作り直す（マップ更新・色付けが参照する）。
    let mut current_frame_info = CurrentFrameInfo {
        current_global_pose: Matrix4::<f64>::identity(),
        current_velocity: Vector3::<f64>::zeros(),
    };
    // ESKF は最初のフレーム開始時刻が分かってから初期化する。
    let mut eskf: Option<Eskf> = None;
    // <--- Initialize current frame info --->

    // <--- Initialize SLAM map --->
    let local_map_config = LocalMapConfig {
        index_voxel_size: LOCAL_MAP_VOXEL_SIZE,
        max_points_per_voxel: 20,
        min_points_per_voxel: 5,
        min_observed_frames_per_voxel: 3,
        max_frames: 50,
        max_distance: MAX_DIST_FOR_VOXEL_MAP,
    };

    let global_map_config = LocalMapConfig {
        index_voxel_size: GLOBAL_MAP_VOXEL_SIZE,
        max_points_per_voxel: 20,
        min_points_per_voxel: 2,
        min_observed_frames_per_voxel: 2,
        max_frames: 50,
        max_distance: MAX_DIST_FOR_VOXEL_MAP,
    };
    let expected_global_voxel_capacity = pcd_files
        .len()
        .saturating_mul(GLOBAL_MAP_EXPECTED_NEW_VOXELS_PER_FRAME);
    let mut slam_map = SLAMMap {
        global_voxel_map: LOCALMap::with_voxel_capacity(
            global_map_config,
            expected_global_voxel_capacity,
        ),
        local_voxel_map: LOCALMap::new(local_map_config),
    };
    // 画像キーフレームの視覚点選びで、GlobalMap 全体ではなく視野内のブロックだけを調べるため。
    slam_map
        .global_voxel_map
        .enable_block_index(GLOBAL_MAP_BLOCK_INDEX_SIZE_M);
    let surface_filter_config = SurfaceFilterConfig {
        neighbor_radius_voxels: SURFACE_NEIGHBOR_RADIUS_VOXELS,
        min_neighbors: SURFACE_MIN_NEIGHBORS,
        min_ransac_inliers: SURFACE_MIN_RANSAC_INLIERS,
        min_center_observed_frames: SURFACE_MIN_CENTER_OBSERVED_FRAMES,
        ransac_iterations: SURFACE_RANSAC_ITERATIONS,
        ransac_confidence: SURFACE_RANSAC_CONFIDENCE,
        ransac_min_iterations: SURFACE_RANSAC_MIN_ITERATIONS,
        ransac_inlier_distance_m: SURFACE_RANSAC_INLIER_DISTANCE_M,
        min_inlier_ratio: SURFACE_MIN_INLIER_RATIO,
        min_planarity: SURFACE_MIN_PLANARITY,
        max_surface_variation: SURFACE_MAX_VARIATION,
        max_pca_rmse_m: SURFACE_MAX_PCA_RMSE_M,
        max_center_distance_m: SURFACE_MAX_CENTER_DISTANCE_M,
    };
    let world_map_update_filter_config = WorldMapUpdateFilterConfig {
        mature_plane_search_radius_voxels: WORLD_UPDATE_PLANE_SEARCH_RADIUS_VOXELS,
        min_mature_observed_frames: WORLD_UPDATE_MIN_MATURE_OBSERVED_FRAMES,
        accept_distance_m: WORLD_UPDATE_ACCEPT_DISTANCE_M,
        pending_distance_m: WORLD_UPDATE_PENDING_DISTANCE_M,
        project_accepted_points: true,
        pending_max_age_frames: WORLD_UPDATE_PENDING_MAX_AGE_FRAMES,
    };
    // <--- Initialize SLAM map --->

    let mut prev_frame_start_time: f64 = 0.0;
    let mut frame_logs: Vec<FrameLog> = Vec::new();
    // 各フレームの位置合わせ結果（LiDAR / 画像の姿勢と RMSE）。最後に JSON で保存する。
    let mut registration_results: Vec<FrameRegistrationResult> = Vec::with_capacity(pcd_files.len());
    let frame_cloud_dir = format!("{save_dir}/{FRAME_COLORED_CLOUD_SUBDIR}");
    std::fs::create_dir_all(&frame_cloud_dir)?;

    // GlobalMap の各セルは、スコア（距離 × 角度 × 露光 × 鮮鋭さ）が最も高い 1 回の観測の色を持つ。
    // 暗すぎる・ブレすぎる・白飛びの多い画像のフレームでは色を付けない。
    let color_selection_config = ColorSelectionConfig::default();
    log::info!("Color selection config: {color_selection_config:?}");
    // 最終の色付き点群（区画ごとに 1 回の訪問の点だけを使う）。
    let mut dense_color_map = DenseColorMap::new(DenseColorMapConfig {
        cell_size: FRAME_COLORED_CLOUD_VOXEL_SIZE,
        tile_size: DENSE_COLOR_TILE_SIZE_M,
        visit_window_frames: DENSE_COLOR_VISIT_WINDOW_FRAMES,
        max_visits_per_tile: DENSE_COLOR_MAX_VISITS_PER_TILE,
    });
    log::info!(
        "Dense color map config: {:?}, skip_blurry_frames={}",
        dense_color_map.config,
        DENSE_COLOR_SKIP_BLURRY_FRAMES,
    );

    let frame_count = pcd_files.len();
    let run_start = Instant::now();
    for (i, pcd_path) in pcd_files.iter().enumerate() {
        log::debug!("Frame {i}: start {}", pcd_path.display());
        // フレーム全体の時間はここから測る。処理時間（processing_total）は、ここから
        // ファイル I/O（PCD・画像の読み込み）を引いた値にする。
        let frame_start = Instant::now();

        let load_pcd_start = Instant::now();
        let source_pcd = load_pcd_xyzit(&pcd_path.to_string_lossy())?;
        let load_pcd_time = load_pcd_start.elapsed();

        let timestamp_start = Instant::now();
        let current_frame_start_time = source_pcd
            .iter()
            .map(|p| p.timestamp)
            .fold(f64::INFINITY, f64::min);
        let current_frame_end_time = source_pcd
            .iter()
            .map(|p| p.timestamp)
            .fold(f64::NEG_INFINITY, f64::max);
        let timestamp_time = timestamp_start.elapsed();

        let current_frame_mid_time =
            current_frame_start_time + (current_frame_end_time - current_frame_start_time) * 0.5;

        // 中央時刻との差が50 ms以内の画像を採用する。
        let max_image_time_diff_sec = 0.050;

        // カメラごとに、LiDAR フレームの中央時刻に最も近い画像を選んで読み込む。
        let mut coloring_image_select_time = Duration::ZERO;
        let mut load_image_time = Duration::ZERO;
        let mut camera_frames: Vec<CameraFrame> = Vec::with_capacity(cameras.len());
        for camera in &cameras {
            let select_start = Instant::now();
            let metadata = find_nearest_image_frame(
                &camera.frames,
                current_frame_mid_time,
                max_image_time_diff_sec,
            )
            .cloned();
            coloring_image_select_time += select_start.elapsed();

            let load_start = Instant::now();
            let rgb = match &metadata {
                Some(metadata) => Some(load_rgb_image(
                    &std::path::Path::new(camera.setup.image_dir).join(&metadata.file_name),
                )?),
                None => None,
            };
            load_image_time += load_start.elapsed();

            let image = match (&metadata, rgb) {
                (Some(metadata), Some(rgb)) => {
                    log::debug!(
                        "Frame {i} [image {}] {} lidar_mid={:.6} image_time={:.6} \
                         delta={:+.3} ms size={}x{}",
                        camera.setup.name,
                        metadata.file_name,
                        current_frame_mid_time,
                        metadata.timestamp_sec,
                        (metadata.timestamp_sec - current_frame_mid_time) * 1000.0,
                        rgb.width(),
                        rgb.height(),
                    );
                    if (rgb.width(), rgb.height()) != (metadata.width, metadata.height) {
                        log::warn!(
                            "Frame {i}: {} image {} is {}x{} but its metadata says {}x{}",
                            camera.setup.name,
                            metadata.file_name,
                            rgb.width(),
                            rgb.height(),
                            metadata.width,
                            metadata.height,
                        );
                    }
                    let intrinsics = camera
                        .setup
                        .calibration
                        .intrinsics_for_image_size(rgb.width(), rgb.height())?;
                    Some((rgb, intrinsics))
                }
                _ => {
                    log::debug!(
                        "Frame {i} [image {}] no image within {:.0} ms of lidar_mid={:.6}",
                        camera.setup.name,
                        max_image_time_diff_sec * 1000.0,
                        current_frame_mid_time,
                    );
                    None
                }
            };
            camera_frames.push(CameraFrame { metadata, image });
        }

        let imu_sample_count = count_imu_samples_in_time_range(
            &imu_data,
            current_frame_start_time,
            current_frame_end_time,
        );
        if imu_sample_count < MIN_IMU_SAMPLES_PER_POINT_CLOUD_FRAME {
            log::warn!(
                "Frame {i}: only {imu_sample_count} IMU samples in point-cloud interval \
                 [{current_frame_start_time:.6}, {current_frame_end_time:.6}] s \
                 (minimum {MIN_IMU_SAMPLES_PER_POINT_CLOUD_FRAME}); \
                 IMU/LiDAR timestamps may be misaligned"
            );
        }

        if i == 0 {
            prev_frame_start_time = current_frame_start_time;
        }

        // 最初のフレームだけ ESKF の初期化（静止区間の推定）もここに含める。
        let predict_pose_start = Instant::now();
        let filter = eskf.get_or_insert_with(|| {
            let filter = initialize_eskf(
                &imu_data,
                imu_to_lidar,
                imu_origin_in_lidar_frame,
                current_frame_start_time,
            );
            current_frame_info.current_global_pose = filter.lidar_pose();
            current_frame_info.current_velocity = filter.state.vel;
            filter
        });

        // <--- Predict pose by IMU (ESKF propagation) --->
        // 名目状態（バイアスを引いて積分）と共分散 P を前フレーム開始 → 今フレーム開始へ進め、
        // その結果を LiDAR 反復更新の事前分布として固定する。
        let imu_steps =
            filter.propagate(&imu_data, prev_frame_start_time, current_frame_start_time);
        let predicted_state = filter.state;
        let predicted_pose = filter.lidar_pose();
        let mut lidar_update = filter.begin_lidar_update();
        if lidar_update.is_none() {
            log::warn!(
                "Frame {i}: ESKF covariance is not positive definite; LiDAR update disabled"
            );
        }
        let predict_pose_time = predict_pose_start.elapsed();
        // <--- Predict pose by IMU (ESKF propagation) --->

        // <--- Build rotation trajectory --->
        // deskew にも推定済みのジャイロバイアスを反映する。
        let rotation_trajectory_start = Instant::now();
        let rotation_traj = build_rotation_trajectory(
            &imu_data,
            current_frame_start_time,
            current_frame_end_time,
            &imu_to_lidar,
            &filter.state.bg,
        );
        let rotation_trajectory_time = rotation_trajectory_start.elapsed();
        // <--- Build rotation trajectory --->

        // --- Deskew source pcd ---
        let deskew_start = Instant::now();
        let deskewed_points = deskew_points(
            &source_pcd,
            &rotation_traj,
            &imu_to_lidar,
            current_frame_start_time,
            MIN_DIST,
            MAX_DIST,
        );
        let deskew_time = deskew_start.elapsed();
        // --- Deskew source pcd ---

        // --- Downsample deskewed points ---
        let voxel_start = Instant::now();
        let (local_source, global_source) = voxel_downsample_points_and_maps_dual(
            &deskewed_points,
            DOWNSAMPLE_VOXEL_SIZE,
            GLOBAL_MAP_VOXEL_SIZE,
        );
        let voxel_end = voxel_start.elapsed();
        let downsampled_source_points_for_local = local_source.points;
        let downsampled_source_points_for_global = global_source.points;
        log::debug!(
            "Frame {i} [input] points={} deskewed={} -> local={} global={} | \
             imu samples={imu_sample_count} propagated={imu_steps} steps over {:.1} ms",
            source_pcd.len(),
            deskewed_points.len(),
            downsampled_source_points_for_local.len(),
            downsampled_source_points_for_global.len(),
            (current_frame_start_time - prev_frame_start_time) * 1000.0,
        );
        // --- Downsample deskewed points ---

        // The source voxel maps were populated while emitting the centroids
        // (included in the downsample time).
        let source_voxel_map = local_source.voxel_map;
        let source_voxel_map_for_global = global_source.voxel_map;

        // --- ICP (Point to Plane) ---
        // IMU 予測姿勢を初期値として (R, t) を取り出す
        let pred_pose = predicted_pose.cast::<f32>();
        let pred_r: Matrix3<f32> = pred_pose.fixed_view::<3, 3>(0, 0).into();
        let pred_t: Vector3<f32> = pred_pose.fixed_view::<3, 1>(0, 3).into();
        let mut r_mat = pred_r;
        let mut t_vec = pred_t;
        // ESKF の反復点（15次元）。ICP の (r_mat, t_vec) は常にこの状態から導出する。
        let mut iter_state = predicted_state;
        let mut eskf_update_applied = false;
        let mut eskf_prior_cost: Option<f64> = None;

        let local_map_was_empty = slam_map.local_voxel_map.voxel_map.is_empty();
        let source_point_count = source_voxel_map.len();
        let min_correspondences = ICP_MIN_CORRESPONDENCES
            .max((source_point_count as f32 * ICP_MIN_CORRESPONDENCE_RATIO).ceil() as usize);
        let mut previous_rmse: Option<f32> = None;
        let mut final_rmse: Option<f32> = None;
        let mut final_correspondence_count = 0usize;
        let mut final_correspondence_ratio = 0.0f32;
        let mut final_observable_rank = 0usize;
        let mut final_eigenvalue_ratio: Option<f32> = None;
        let mut icp_ok = false; // ICP が有効な解を得られたか
        let mut vertical_recovery_attempted = false;
        let mut use_vertical_recovery_correspondences = false;
        let mut vertical_recovery_pose = false;
        let mut icp_correspondence_search_time = Duration::ZERO;
        let mut icp_linear_system_time = Duration::ZERO;
        let mut icp_solver_time = Duration::ZERO;
        // ログ用: 実行した反復数と、反復を終えた理由（判定には使わない）。
        let mut icp_iterations = 0usize;
        let mut icp_stop_reason = "max_iterations";

        let loop_start = Instant::now();

        if local_map_was_empty {
            icp_stop_reason = "empty_local_map";
        } else if let Some(update) = lidar_update.as_mut() {
            for iter in 0..ICP_ITERATIONS {
                icp_iterations = iter + 1;
                // 対応点をピックアップ
                // - source はローカル座標、target (local_voxel_map) はワールド座標
                // - 現在の (R,t) 推定値で source をワールド変換してから近傍探索
                let recovery_iteration = use_vertical_recovery_correspondences;
                let (
                    search_range,
                    max_dist_factor,
                    source_plane_score_threshold,
                    source_to_plane_max_distance_m,
                ) = if recovery_iteration {
                    (
                        ICP_VERTICAL_RECOVERY_SEARCH_RANGE,
                        ICP_VERTICAL_RECOVERY_MAX_DIST_FACTOR,
                        ICP_VERTICAL_RECOVERY_SOURCE_PLANE_SCORE_THRESHOLD,
                        ICP_VERTICAL_RECOVERY_SOURCE_TO_PLANE_MAX_DISTANCE_M,
                    )
                } else {
                    (
                        SEARCH_RANGE,
                        MAX_DIST_FACTOR,
                        LOCAL_SOURCE_PLANE_SCORE_THRESHOLD,
                        LOCAL_SOURCE_TO_PLANE_MAX_DISTANCE_M,
                    )
                };
                let pickup_start = Instant::now();
                let correspondences = pickup_valid_source_points::<LOCAL_KNN_K>(
                    &source_voxel_map,
                    &slam_map.local_voxel_map.voxel_map,
                    slam_map.local_voxel_map.config.index_voxel_size,
                    search_range,
                    max_dist_factor,
                    LOCAL_PLANE_POINT_DISTANCE_THRESHOLD_M,
                    source_plane_score_threshold,
                    Some(source_to_plane_max_distance_m),
                    Some(LOCAL_MIN_PLANARITY),
                    &r_mat,
                    &t_vec,
                );
                let correspondence_ratio = if source_point_count > 0 {
                    correspondences.len() as f32 / source_point_count as f32
                } else {
                    0.0
                };
                let pickup_end = pickup_start.elapsed();
                icp_correspondence_search_time += pickup_end;
                log::trace!(
                    "Frame {i} ICP iter {iter}{}: {} correspondences ({:.1}%) in {:.3} ms",
                    if recovery_iteration {
                        " [vertical recovery]"
                    } else {
                        ""
                    },
                    correspondences.len(),
                    correspondence_ratio * 100.0,
                    duration_ms(pickup_end),
                );

                // A coarse Z estimate only needs a stable planar subset. The
                // recovered pose is still required to pass the normal 5% gate.
                let required_correspondences = if recovery_iteration {
                    ICP_MIN_CORRESPONDENCES
                } else {
                    min_correspondences
                };
                if correspondences.len() < required_correspondences {
                    log::warn!(
                        "Frame {i}: ICP iter {iter}: insufficient correspondences: {} < {}",
                        correspondences.len(),
                        required_correspondences,
                    );
                    if !vertical_recovery_attempted {
                        vertical_recovery_attempted = true;
                        use_vertical_recovery_correspondences = true;
                        log::warn!(
                            "Frame {i}: ICP iter {iter}: retrying with world-Z-only recovery \
                             matching"
                        );
                        continue;
                    }
                    icp_stop_reason = "insufficient_correspondences";
                    break;
                }

                // 線形システム構築
                let system_start = Instant::now();
                let system = build_robust_point_to_plane_system(
                    &correspondences,
                    &r_mat,
                    &t_vec,
                    ICP_HUBER_DELTA_M,
                );
                let system_end = system_start.elapsed();
                icp_linear_system_time += system_end;

                let solve_start = Instant::now();
                let solve_result = solve_icp_delta_observable(
                    &system,
                    ICP_DAMPING,
                    ICP_RELATIVE_EIGENVALUE_THRESHOLD,
                );
                let solve_end = solve_start.elapsed();
                icp_solver_time += solve_end;
                let Some(solve_result) = solve_result else {
                    log::warn!("Frame {i}: ICP iter {iter}: observable solve failed");
                    icp_stop_reason = "solve_failed";
                    break;
                };
                if solve_result.observable_rank < ICP_MIN_OBSERVABLE_RANK {
                    log::warn!(
                        "Frame {i}: ICP iter {iter}: degenerate geometry (observable rank {} < {})",
                        solve_result.observable_rank,
                        ICP_MIN_OBSERVABLE_RANK,
                    );
                    icp_stop_reason = "degenerate";
                    break;
                }

                // ESKF の反復更新: ICP の 6×6 系に IMU 予測（事前分布）を足して 15次元で解く。
                // 上の observable solve は退化判定とログ用で、通常反復の更新量には使わない。
                // 退化方向は事前項が予測側へ寄せるので、固有値の切り捨ては不要になる。
                let candidate_state = if recovery_iteration {
                    // 粗い Z 補正: ICP 単体の解のワールド Z 並進だけを使い、反復の開始点をずらす。
                    // 予測の Z が信用できなかったことを事前分布にも反映し、
                    // 後続の通常反復で事前項が予測の Z へ引き戻さないようにする。
                    let dz = retain_world_z_translation(&solve_result.delta)[5] as f64;
                    update.inflate_position_variance(2, dz.abs());
                    let mut shifted = iter_state;
                    shifted.pos.z += dz;
                    shifted
                } else {
                    let eskf_solve_start = Instant::now();
                    let step = update.solve_step(&iter_state, &system);
                    icp_solver_time += eskf_solve_start.elapsed();
                    let Some(dx) = step else {
                        log::warn!("Frame {i}: ICP iter {iter}: ESKF iterated update solve failed");
                        icp_stop_reason = "eskf_solve_failed";
                        break;
                    };
                    iter_state.boxplus(&dx)
                };
                let (candidate_r, candidate_t) = update.lidar_rt_f32(&candidate_state);

                let (delta_translation_m, delta_rotation_deg) =
                    pose_correction_magnitudes(&r_mat, &t_vec, &candidate_r, &candidate_t);
                let (total_translation_correction_m, total_rotation_correction_deg) =
                    pose_correction_magnitudes(&pred_r, &pred_t, &candidate_r, &candidate_t);
                let max_translation_correction_m = if recovery_iteration || vertical_recovery_pose {
                    ICP_VERTICAL_RECOVERY_MAX_TRANSLATION_CORRECTION_M
                } else {
                    ICP_MAX_TRANSLATION_CORRECTION_M
                };

                if total_translation_correction_m > max_translation_correction_m
                    || total_rotation_correction_deg > ICP_MAX_ROTATION_CORRECTION_DEG
                {
                    log::warn!(
                        "Frame {i}: ICP iter {iter}: correction exceeds prediction gate: \
                         translation={total_translation_correction_m:.4} m, \
                         rotation={total_rotation_correction_deg:.3} deg",
                    );
                    icp_stop_reason = "correction_gate";
                    break;
                }

                // 目的関数 = 点のロバストコスト/σ² + 事前項。両方を含めて改善を確認する。
                let candidate_cost = compute_robust_cost(
                    &correspondences,
                    &candidate_r,
                    &candidate_t,
                    ICP_HUBER_DELTA_M,
                );
                let current_total_cost = update.total_cost(&iter_state, system.cost);
                let candidate_total_cost = update.total_cost(&candidate_state, candidate_cost);
                if !candidate_total_cost.is_finite()
                    || candidate_total_cost > current_total_cost * (1.0 + 1e-5) + 1e-8
                {
                    log::warn!(
                        "Frame {i}: ICP iter {iter}: total cost did not improve \
                         ({:.6} -> {:.6}; robust {:.6} -> {:.6})",
                        current_total_cost,
                        candidate_total_cost,
                        system.cost,
                        candidate_cost,
                    );
                    icp_stop_reason = "cost_not_improved";
                    break;
                }

                let applied_dz = candidate_state.pos.z - iter_state.pos.z;
                iter_state = candidate_state;
                r_mat = candidate_r;
                t_vec = candidate_t;
                icp_ok = true;
                if recovery_iteration {
                    vertical_recovery_pose = true;
                    use_vertical_recovery_correspondences = false;
                    previous_rmse = None;
                    log::warn!(
                        "Frame {i}: ICP iter {iter}: applied coarse world-Z recovery \
                         dz={applied_dz:.4} m; returning to normal matching for validation",
                    );
                }

                // RMSE を計算して収束チェック
                let rmse = compute_rmse(&correspondences, &r_mat, &t_vec);
                final_rmse = Some(rmse);
                final_correspondence_count = correspondences.len();
                final_correspondence_ratio = correspondence_ratio;
                final_observable_rank = solve_result.observable_rank;
                final_eigenvalue_ratio = Some(solve_result.min_observable_eigenvalue_ratio);
                log::trace!(
                    "Frame {i} ICP iter {iter}: used={}, robust_cost={:.6}->{:.6}, rmse={:.6}, \
                     rank={}, min_eigen_ratio={:.3e}, delta_t={:.4} m, delta_r={:.3} deg, \
                     system={:.3} ms, solve={:.3} ms",
                    system.used_count,
                    system.cost,
                    candidate_cost,
                    rmse,
                    solve_result.observable_rank,
                    solve_result.min_observable_eigenvalue_ratio,
                    delta_translation_m,
                    delta_rotation_deg,
                    duration_ms(system_end),
                    duration_ms(solve_end),
                );

                let rmse_converged = previous_rmse
                    .is_some_and(|previous| (previous - rmse).abs() < ICP_RMSE_CHANGE_THRESHOLD_M);
                previous_rmse = Some(rmse);
                if recovery_iteration {
                    continue;
                }
                if rmse_converged
                    && delta_translation_m < ICP_TRANSLATION_DELTA_THRESHOLD_M
                    && delta_rotation_deg < ICP_ROTATION_DELTA_THRESHOLD_DEG
                {
                    icp_stop_reason = "converged";
                    break;
                }
            }

            // Rebuild correspondences at the accepted pose so stale matches cannot
            // make a bad final pose look valid.
            if icp_ok {
                let final_pickup_start = Instant::now();
                let correspondences = pickup_valid_source_points::<LOCAL_KNN_K>(
                    &source_voxel_map,
                    &slam_map.local_voxel_map.voxel_map,
                    slam_map.local_voxel_map.config.index_voxel_size,
                    SEARCH_RANGE,
                    MAX_DIST_FACTOR,
                    LOCAL_PLANE_POINT_DISTANCE_THRESHOLD_M,
                    LOCAL_SOURCE_PLANE_SCORE_THRESHOLD,
                    Some(LOCAL_SOURCE_TO_PLANE_MAX_DISTANCE_M),
                    Some(LOCAL_MIN_PLANARITY),
                    &r_mat,
                    &t_vec,
                );
                icp_correspondence_search_time += final_pickup_start.elapsed();
                final_correspondence_count = correspondences.len();
                final_correspondence_ratio = if source_point_count > 0 {
                    correspondences.len() as f32 / source_point_count as f32
                } else {
                    0.0
                };
                final_rmse = Some(compute_rmse(&correspondences, &r_mat, &t_vec));

                let final_system_start = Instant::now();
                let final_system = build_robust_point_to_plane_system(
                    &correspondences,
                    &r_mat,
                    &t_vec,
                    ICP_HUBER_DELTA_M,
                );
                icp_linear_system_time += final_system_start.elapsed();
                let final_solve_start = Instant::now();
                let final_solve = solve_icp_delta_observable(
                    &final_system,
                    ICP_DAMPING,
                    ICP_RELATIVE_EIGENVALUE_THRESHOLD,
                );
                icp_solver_time += final_solve_start.elapsed();
                final_observable_rank = 0;
                final_eigenvalue_ratio = None;
                if let Some(result) = &final_solve {
                    final_observable_rank = result.observable_rank;
                    final_eigenvalue_ratio = Some(result.min_observable_eigenvalue_ratio);
                }

                let final_quality_ok = final_correspondence_count >= min_correspondences
                    && final_observable_rank >= ICP_MIN_OBSERVABLE_RANK
                    && final_rmse
                        .is_some_and(|rmse| rmse.is_finite() && rmse <= ICP_MAX_FINAL_RMSE_M);
                if !final_quality_ok {
                    log::warn!(
                        "Frame {i}: final ICP quality rejected: correspondences={} (min {}), \
                         rank={}, rmse={:?}",
                        final_correspondence_count,
                        min_correspondences,
                        final_observable_rank,
                        final_rmse,
                    );
                    icp_ok = false;
                    icp_stop_reason = "final_quality";
                }

                if icp_ok {
                    // 収束点で作り直した最終系から事後共分散を求め、ESKF に反映する。
                    // ここで初めて filter の状態が書き換わる（失敗時は予測のまま残る）。
                    match update.posterior_covariance(&iter_state, &final_system) {
                        Some(posterior_cov) => {
                            eskf_prior_cost = Some(update.prior_cost(&iter_state));
                            filter.accept_update(iter_state, posterior_cov);
                            eskf_update_applied = true;
                        }
                        None => {
                            log::warn!(
                                "Frame {i}: ESKF posterior covariance is not positive definite"
                            );
                            icp_ok = false;
                            icp_stop_reason = "posterior_covariance";
                        }
                    }
                }
            }

            if !icp_ok {
                // ESKF は更新せず、予測状態と膨らんだ共分散のまま次フレームへ進む。
                log::warn!(
                    "Frame {i}: ICP rejected ({icp_stop_reason}); using IMU prediction, \
                     map update skipped"
                );
                r_mat = pred_r;
                t_vec = pred_t;
            }
        } else {
            icp_stop_reason = "eskf_unavailable";
            log::warn!(
                "Frame {i}: ESKF update unavailable; using IMU prediction, map update skipped"
            );
        }
        let loop_end = loop_start.elapsed();
        log::debug!(
            "Frame {i} [icp] stop={icp_stop_reason} iterations={icp_iterations} \
             z_recovery={vertical_recovery_pose} corr={final_correspondence_count} \
             (min {min_correspondences}) rank={final_observable_rank} min_eigen_ratio={}",
            final_eigenvalue_ratio.map_or_else(|| "-".to_string(), |ratio| format!("{ratio:.3e}")),
        );
        // --- ICP (Point to Plane) ---

        // ICP diagnostics describe the accepted LiDAR solution, before visual refinement.
        let (icp_translation_correction_m, icp_rotation_correction_deg) = if icp_ok {
            pose_correction_magnitudes(&pred_r, &pred_t, &r_mat, &t_vec)
        } else {
            (0.0, 0.0)
        };
        let map_update_allowed = local_map_was_empty || icp_ok;
        // LiDAR 点群による位置合わせの結果姿勢（画像位置合わせで補正される前）。
        let lidar_registered_pose = filter.lidar_pose();
        let lidar_registration_status = if local_map_was_empty || lidar_update.is_none() {
            "skipped"
        } else if icp_ok {
            "ok"
        } else {
            "rejected"
        };

        // --- Direct image alignment: keyframe 9x9 patches -> current image ---
        // キーフレーム K のパッチ（GlobalMap の Planar 点＋法線付き平面）を今の画像へ投影し、
        // 輝度が一致するように状態を補正する。残差は画像時刻で評価するが、更新するのは
        // LiDAR フレーム開始時刻の 15 次元状態。以後の処理（色付け・マップ更新・次の IMU
        // 予測）はすべてこの更新後の状態を使う。GlobalMap はこのフレームの点を入れる前の状態。
        // カメラは設定の順に 1 台ずつ処理する。前のカメラの補正後の状態（と共分散）が、次の
        // カメラの事前分布になる（観測が独立とみなせるときの逐次更新）。キーフレームはカメラごと。
        let visual_alignment_start = Instant::now();
        let mut visual_alignment_logs: Vec<VisualAlignmentLog> = Vec::with_capacity(cameras.len());
        // 各カメラの画像位置合わせの後の LiDAR 姿勢（registration_results 用）。
        let mut poses_after_visual: Vec<Matrix4<f64>> = Vec::with_capacity(cameras.len());
        for (camera, camera_frame) in cameras.iter_mut().zip(&camera_frames) {
            let mut log = VisualAlignmentLog::default();
            if !visual_alignment_enabled {
                log.status = "disabled".into();
            } else if !map_update_allowed {
                log.status = "lidar_rejected".into();
            } else if let (Some(metadata), Some((rgb, intrinsics))) =
                (camera_frame.metadata.as_ref(), camera_frame.image.as_ref())
            {
                log = camera.aligner.process_frame(
                    filter,
                    &VisualFrame {
                        imu: &imu_data,
                        frame_start_time: current_frame_start_time,
                        image_time: metadata.timestamp_sec,
                        frame_index: i as u64,
                        rgb,
                        camera: intrinsics,
                        camera_from_lidar: &camera.camera_from_lidar,
                        frame_points: &deskewed_points,
                        planar_map: &slam_map.global_voxel_map.voxel_map,
                        planar_blocks: slam_map.global_voxel_map.block_index(),
                    },
                );
            } else {
                log.status = "no_image".into();
            }
            log::debug!(
                "Frame {i} [visual {}] status={} patches={} (visible={} occluded={}) \
                 rmse={}->{} | keyframe={} age={} points={} visible_ratio={} failures={} \
                 event={} new_points={}",
                camera.setup.name,
                log.status,
                log.matched_patches,
                log.visible_patches,
                log.occluded_patches,
                format_optional(log.initial_rmse, 3),
                format_optional(log.final_rmse, 3),
                log.keyframe_frame_index
                    .map_or_else(|| "-".to_string(), |index| index.to_string()),
                log.keyframe_age_frames,
                log.keyframe_points,
                format_optional(log.visible_ratio, 3),
                log.consecutive_failures,
                log.keyframe_event,
                log.new_keyframe_points,
            );
            visual_alignment_logs.push(log);
            poses_after_visual.push(filter.lidar_pose());
        }
        let visual_alignment_time = visual_alignment_start.elapsed();
        // Keep geometric filtering and map insertion at the SAME final pose.
        let final_lidar_pose = filter.lidar_pose().cast::<f32>();
        r_mat = final_lidar_pose.fixed_view::<3, 3>(0, 0).into_owned();
        t_vec = final_lidar_pose.fixed_view::<3, 1>(0, 3).into_owned();

        // --- Update current frame info ---
        let pose_update_start = Instant::now();
        let prev_pos = current_frame_info
            .current_global_pose
            .fixed_view::<3, 1>(0, 3)
            .into_owned();
        let prev_r: Matrix3<f64> = current_frame_info
            .current_global_pose
            .fixed_view::<3, 3>(0, 0)
            .into_owned();

        // 姿勢・速度は ESKF の状態から取る（更新成功時は事後推定、失敗時は IMU 予測）。
        // 速度は位置差分ではなく推定値なので、2 m/s の頭打ちも不要になった。
        let new_global_pose = filter.lidar_pose();
        let r64: Matrix3<f64> = new_global_pose.fixed_view::<3, 3>(0, 0).into_owned();
        let new_pos = new_global_pose.fixed_view::<3, 1>(0, 3).into_owned();
        let new_velocity = filter.state.vel;
        let covariance_summary = filter.covariance_summary();

        current_frame_info.current_global_pose = new_global_pose;
        current_frame_info.current_velocity = new_velocity;
        let pose_state_update_time = pose_update_start.elapsed();
        log::debug!(
            "Frame {i} [eskf] lidar_update={} v=[{:.3}, {:.3}, {:.3}] m/s \
             bg=[{:.5}, {:.5}, {:.5}] rad/s ba=[{:.4}, {:.4}, {:.4}] m/s^2 \
             pos_std=[{:.4}, {:.4}, {:.4}] m prior_cost={}",
            eskf_update_applied,
            new_velocity.x,
            new_velocity.y,
            new_velocity.z,
            filter.state.bg.x,
            filter.state.bg.y,
            filter.state.bg.z,
            filter.state.ba.x,
            filter.state.ba.y,
            filter.state.ba.z,
            covariance_summary.position_m[0],
            covariance_summary.position_m[1],
            covariance_summary.position_m[2],
            format_optional(eskf_prior_cost, 3),
        );

        // --- Colorize the registered frame ---
        // カメラごとに、画像時刻の名目状態と LiDAR 姿勢・カメラ姿勢・カメラの動きを求める
        // （状態はカメラの動き＝ブレ量の予測にも使う）。
        let coloring_image_pose_start = Instant::now();
        let image_poses: Vec<Option<CameraImagePose>> = cameras
            .iter()
            .zip(&camera_frames)
            .map(|(camera, camera_frame)| {
                let (Some(metadata), Some(_)) =
                    (camera_frame.metadata.as_ref(), camera_frame.image.as_ref())
                else {
                    return None;
                };
                let image_time = metadata.timestamp_sec;
                let imu_covers_interval = imu_data
                    .first()
                    .is_some_and(|s| s.timestamp <= current_frame_start_time)
                    && imu_data.last().is_some_and(|s| s.timestamp >= image_time);
                if image_time < current_frame_start_time || !imu_covers_interval {
                    log::warn!(
                        "Frame {i}: cannot predict {} image pose at {:.9}",
                        camera.setup.name,
                        image_time,
                    );
                    return None;
                }
                // 共分散は触らず、名目状態（バイアス補正済み）だけを画像時刻まで進める。
                let image_state: NavState =
                    filter.predict_nominal(&imu_data, current_frame_start_time, image_time);
                let lidar_pose = filter.lidar_pose_of(&image_state);
                let camera_from_world = camera.camera_from_lidar * lidar_pose.try_inverse()?;
                let motion = camera_motion_at(
                    &imu_data,
                    &filter.imu_model,
                    &image_state,
                    &filter.imu_origin_in_lidar,
                    &camera.camera_from_lidar,
                    image_time,
                    CAMERA_MOTION_HALF_WINDOW_S,
                );
                log::trace!(
                    "Frame {i}: {} camera_from_world_at_image=\n{}",
                    camera.setup.name,
                    camera_from_world
                );
                Some(CameraImagePose {
                    lidar_pose,
                    camera_from_world,
                    motion,
                })
            })
            .collect();
        let coloring_image_pose_time = coloring_image_pose_start.elapsed();

        // 開始時刻基準の点群 → 世界座標 → 画像時刻のカメラ座標で投影し、カメラごとに画素の色を取る。
        let coloring_projection_start = Instant::now();
        let point_samples: Vec<Option<Vec<Option<PixelSample>>>> = camera_frames
            .iter()
            .zip(&image_poses)
            .map(|(camera_frame, image_pose)| {
                let ((rgb, intrinsics), image_pose) =
                    (camera_frame.image.as_ref()?, image_pose.as_ref()?);
                let camera_from_lidar_start =
                    image_pose.camera_from_world * current_frame_info.current_global_pose;
                Some(sample_point_colors(
                    &deskewed_points,
                    &camera_from_lidar_start,
                    intrinsics,
                    rgb,
                ))
            })
            .collect();
        let coloring_projection_time = coloring_projection_start.elapsed();

        // 2 台に写った点は、光軸に近い方のカメラの色を使う（色は混ぜない）。
        let coloring_colorize_start = Instant::now();
        let frame_point_colors =
            pick_point_colors(&point_samples, deskewed_points.len(), |_, _| true);
        let colored_world_points = colorize_world_points(
            &deskewed_points,
            &current_frame_info.current_global_pose,
            Some(&frame_point_colors),
        )?;
        let coloring_colorize_time = coloring_colorize_start.elapsed();

        if log::log_enabled!(log::Level::Debug) {
            for (((camera, camera_frame), image_pose), samples) in cameras
                .iter()
                .zip(&camera_frames)
                .zip(&image_poses)
                .zip(&point_samples)
            {
                let image_pose_text = match (camera_frame.metadata.as_ref(), image_pose.as_ref()) {
                    (Some(metadata), Some(image_pose)) => format!(
                        "image_pose dt={:.1} ms pos=[{:.3}, {:.3}, {:.3}]",
                        (metadata.timestamp_sec - current_frame_start_time) * 1000.0,
                        image_pose.lidar_pose[(0, 3)],
                        image_pose.lidar_pose[(1, 3)],
                        image_pose.lidar_pose[(2, 3)],
                    ),
                    _ => "image_pose -".to_string(),
                };
                let projected_count = samples
                    .as_ref()
                    .map_or(0, |samples| samples.iter().flatten().count());
                log::debug!(
                    "Frame {i} [project {}] {image_pose_text} | projected={projected_count}/{}",
                    camera.setup.name,
                    deskewed_points.len(),
                );
            }
            let colored_count = colored_world_points
                .iter()
                .filter(|point| point.rgb.is_some())
                .count();
            log::debug!(
                "Frame {i} [project] colored={colored_count}/{} (all cameras)",
                colored_world_points.len(),
            );
        }
        // --- Colorize the registered frame ---
        // --- Update current frame info ---

        // --- Record frame log ---
        let frame_log_record_start = Instant::now();
        let translation_m = (new_pos - prev_pos).norm();
        let delta_r = r64 * prev_r.transpose();
        let rotation_deg = ((delta_r.trace() - 1.0) / 2.0)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();

        // --- Record frame log ---
        // Coloring is reported separately, so pose_update covers only the pose
        // state update and the frame-log bookkeeping around it.
        let pose_update_time = pose_state_update_time + frame_log_record_start.elapsed();

        // --- Filter valid source points, then update the WorldMap ---
        // ローカルマップが空（初回フレーム）の場合はフィルタなしで全点追加。
        // それ以外は pickup_valid_source_points で平面に乗っている点だけ抽出し、
        // ICP 収束後の最終姿勢 (r_mat, t_vec) でワールドマップに追加する。
        let global_filter_start = Instant::now();
        // 点と、その点の面の法線（ワールド座標。LocalMap の近傍平面）。法線は色付けの
        // 角度の項に使う。初回フレームは平面対応がないので法線なし。
        let (global_source_points, global_source_normals): (
            Vec<Point3<f32>>,
            Vec<Option<Vector3<f32>>>,
        ) = if !map_update_allowed {
            (Vec::new(), Vec::new())
        } else if local_map_was_empty {
            (
                downsampled_source_points_for_global.clone(),
                vec![None; downsampled_source_points_for_global.len()],
            )
        } else {
            let valid = pickup_valid_source_points::<GLOBAL_KNN_K>(
                &source_voxel_map_for_global,
                &slam_map.local_voxel_map.voxel_map,
                slam_map.local_voxel_map.config.index_voxel_size,
                SEARCH_RANGE,
                MAX_DIST_FACTOR,
                GLOBAL_PLANE_POINT_DISTANCE_THRESHOLD_M,
                GLOBAL_SOURCE_PLANE_SCORE_THRESHOLD,
                Some(GLOBAL_SOURCE_TO_PLANE_MAX_DISTANCE_M),
                Some(GLOBAL_MIN_PLANARITY),
                &r_mat,
                &t_vec,
            );
            valid
                .into_iter()
                .map(|c| (c.src_point, Some(c.plane_normal)))
                .unzip()
        };
        let global_filter_time = global_filter_start.elapsed();

        // --- GlobalMap に付ける色の選択（ベストビュー方式） ---
        // カメラごとに観測を作り、同じ点を 2 台が写していればスコアの高い方を残す。
        // 画像が選べないカメラ（画像なし・姿勢なし・暗すぎ・白飛び・ブレすぎ）は観測を出さない。
        // どのカメラも観測を出さないフレームは LiDAR の位置合わせとマップ更新だけ行い、色は付けない。
        let coloring_global_rgb_start = Instant::now();
        let mut coloring_logs: Vec<ColoringLog> = Vec::with_capacity(cameras.len());
        let mut camera_observations: Vec<Option<Vec<Option<ColorObservation>>>> =
            Vec::with_capacity(cameras.len());
        for (camera_frame, image_pose) in camera_frames.iter().zip(&image_poses) {
            let mut coloring_log = ColoringLog::default();
            let observations = match (
                map_update_allowed,
                camera_frame.image.as_ref(),
                image_pose.as_ref(),
            ) {
                (false, _, _) => {
                    coloring_log.status = "lidar_rejected".into();
                    None
                }
                (true, None, _) => {
                    coloring_log.status = "no_image".into();
                    None
                }
                (true, Some(_), None) => {
                    coloring_log.status = "no_image_pose".into();
                    None
                }
                (true, Some((rgb_image, intrinsics)), Some(image_pose)) => {
                    // LiDARフレーム開始時の座標 → 画像撮影時のカメラ座標
                    let camera_from_lidar_start =
                        image_pose.camera_from_world * current_frame_info.current_global_pose;

                    let selection = select_frame_colors(
                        &color_selection_config,
                        &FrameColorInput {
                            image: rgb_image,
                            camera: intrinsics,
                            camera_from_lidar_start: &camera_from_lidar_start,
                            world_from_lidar_start: &current_frame_info.current_global_pose,
                            points: &global_source_points,
                            normals: &global_source_normals,
                            motion: image_pose.motion.as_ref(),
                            map: &slam_map.global_voxel_map.voxel_map,
                            map_voxel_size: slam_map.global_voxel_map.config.index_voxel_size,
                        },
                    );
                    coloring_log = selection.report;
                    selection.observations
                }
            };
            coloring_logs.push(coloring_log);
            camera_observations.push(observations);
        }
        let (global_source_rgb, merged_counts) =
            merge_color_observations(&camera_observations, global_source_points.len());
        for (coloring_log, merged) in coloring_logs.iter_mut().zip(merged_counts) {
            coloring_log.merged_observations = merged;
        }
        let coloring_global_rgb_time = coloring_global_rgb_start.elapsed();

        let global_map_update_start = Instant::now();
        let global_update_stats = if map_update_allowed {
            slam_map
                .global_voxel_map
                .update_world_map_filtered_with_rgb(
                    &global_source_points,
                    global_source_rgb.as_deref(),
                    &current_frame_info.current_global_pose,
                    &world_map_update_filter_config,
                )
        } else {
            Default::default()
        };
        let global_map_update_time = global_map_update_start.elapsed();
        let color_updates = global_update_stats.color_updates;

        let delayed_surface_start = Instant::now();
        let delayed_surface_stats = slam_map.global_voxel_map.classify_delayed_surface_voxels(
            SURFACE_CLASSIFICATION_DELAY_FRAMES,
            &surface_filter_config,
        );
        let delayed_surface_time = delayed_surface_start.elapsed();
        // --- Filter valid source points, then update the WorldMap ---

        // --- Update the LocalMap with the new frame's points ---
        let local_map_update_start = Instant::now();
        if map_update_allowed {
            slam_map.local_voxel_map.update_with_new_frame(
                &downsampled_source_points_for_local,
                &current_frame_info.current_global_pose,
            );
        }
        let local_map_update_time = local_map_update_start.elapsed();
        // --- Update the LocalMap with the new frame's points ---

        // --- Voxelize the colored frame cloud (saving is disabled; the size is recorded) ---
        // 点はこのフレームの最終姿勢で変換したワールド座標。色のない点は含めない。
        let coloring_frame_cloud_start = Instant::now();
        let frame_colored_cloud =
            voxel_downsample_colored_points(&colored_world_points, FRAME_COLORED_CLOUD_VOXEL_SIZE);
        let coloring_frame_cloud_time = coloring_frame_cloud_start.elapsed();

        // --- 最終の色付き点群の候補として貯める（使う点は最後に区画ごとに選ぶ） ---
        // LiDAR の位置合わせが採用され、画像の質の判定（暗すぎ・白飛び・ブレすぎ）を通った
        // カメラの色だけを使う。白飛びした画素は使わず、2 台に写った点は光軸に近い方の色にする
        // （近い方が白飛びなら、もう 1 台の色）。
        let coloring_dense_map_start = Instant::now();
        let dense_camera_ok: Vec<bool> = coloring_logs
            .iter()
            .map(|coloring_log| {
                map_update_allowed
                    && match coloring_log.status.as_str() {
                        "colored" | "no_candidates" => true,
                        "too_blurry" => !DENSE_COLOR_SKIP_BLURRY_FRAMES,
                        _ => false,
                    }
            })
            .collect();
        let dense_frame_ok = dense_camera_ok.iter().any(|&ok| ok);
        let dense_points_stored = if dense_frame_ok {
            let saturation_level = color_selection_config.saturation_level;
            let dense_colors =
                pick_point_colors(&point_samples, deskewed_points.len(), |camera, sample| {
                    dense_camera_ok[camera] && sample.rgb.iter().all(|&v| v < saturation_level)
                });
            let dense_points = colorize_world_points(
                &deskewed_points,
                &current_frame_info.current_global_pose,
                Some(&dense_colors),
            )?;
            let points =
                voxel_downsample_colored_points(&dense_points, FRAME_COLORED_CLOUD_VOXEL_SIZE);
            dense_color_map.insert_frame(i as u64, &points)
        } else {
            0
        };
        let coloring_dense_map_time = coloring_dense_map_start.elapsed();

        prev_frame_start_time = current_frame_start_time;

        // フレームの処理はここまで。以降は結果とログの記録だけ。
        let frame_total_with_file_io = frame_start.elapsed();
        let frame_processing_time =
            frame_total_with_file_io.saturating_sub(load_pcd_time + load_image_time);
        let measured_icp_detail =
            icp_correspondence_search_time + icp_linear_system_time + icp_solver_time;
        let icp_other_time = loop_end.saturating_sub(measured_icp_detail);
        let coloring_time = coloring_image_select_time
            + coloring_image_pose_time
            + coloring_projection_time
            + coloring_colorize_time
            + coloring_global_rgb_time
            + coloring_frame_cloud_time
            + coloring_dense_map_time;
        let timing = FrameTiming {
            load_pcd_ms: duration_ms(load_pcd_time),
            load_image_ms: duration_ms(load_image_time),
            timestamps_ms: duration_ms(timestamp_time),
            imu_predict_ms: duration_ms(predict_pose_time),
            rotation_trajectory_ms: duration_ms(rotation_trajectory_time),
            deskew_ms: duration_ms(deskew_time),
            downsample_ms: duration_ms(voxel_end),
            icp_ms: duration_ms(loop_end),
            visual_alignment_ms: duration_ms(visual_alignment_time),
            pose_update_ms: duration_ms(pose_update_time),
            global_filter_ms: duration_ms(global_filter_time),
            global_map_update_ms: duration_ms(global_map_update_time),
            delayed_surface_ms: duration_ms(delayed_surface_time),
            local_map_update_ms: duration_ms(local_map_update_time),
            coloring_ms: duration_ms(coloring_time),
            processing_total_ms: duration_ms(frame_processing_time),
            total_with_file_io_ms: duration_ms(frame_total_with_file_io),
            icp_correspondence_search_ms: duration_ms(icp_correspondence_search_time),
            icp_linear_system_ms: duration_ms(icp_linear_system_time),
            icp_solver_ms: duration_ms(icp_solver_time),
            icp_other_ms: duration_ms(icp_other_time),
            coloring_image_select_ms: duration_ms(coloring_image_select_time),
            coloring_image_pose_ms: duration_ms(coloring_image_pose_time),
            coloring_projection_ms: duration_ms(coloring_projection_time),
            coloring_colorize_ms: duration_ms(coloring_colorize_time),
            coloring_global_rgb_ms: duration_ms(coloring_global_rgb_time),
            coloring_frame_cloud_ms: duration_ms(coloring_frame_cloud_time),
            coloring_dense_map_ms: duration_ms(coloring_dense_map_time),
        };

        log::debug!(
            "Frame {i} [map] plane_filter={}/{} | global input={} provisional={} \
             projected={} pending={} pending_voxels={} non_finite={} | surface evaluated={} \
             planar={} non_planar={} unknown={}",
            global_source_points.len(),
            source_voxel_map_for_global.len(),
            global_update_stats.input_points,
            global_update_stats.inserted_provisional,
            global_update_stats.projected_to_mature_plane,
            global_update_stats.held_pending,
            global_update_stats.pending_voxels,
            global_update_stats.rejected_non_finite,
            delayed_surface_stats.evaluated,
            delayed_surface_stats.planar,
            delayed_surface_stats.non_planar,
            delayed_surface_stats.unknown,
        );
        for (camera, coloring_log) in cameras.iter().zip(&coloring_logs) {
            log::debug!(
                "Frame {i} [color {}] status={} exposure_ratio={} (samples={}) median_blur={} px \
                 |w|={} deg/s saturated={} | candidates={} observations={} merged={} \
                 (rejected: saturated={} oblique={} blurry={})",
                camera.setup.name,
                coloring_log.status,
                format_optional(coloring_log.exposure_ratio, 3),
                coloring_log.exposure_samples,
                format_optional(coloring_log.median_blur_px, 2),
                format_optional(coloring_log.angular_speed_deg_s, 1),
                format_optional(coloring_log.saturated_ratio, 3),
                coloring_log.candidates,
                coloring_log.observations,
                coloring_log.merged_observations,
                coloring_log.rejected_saturated,
                coloring_log.rejected_oblique,
                coloring_log.rejected_blurry,
            );
        }
        log::debug!(
            "Frame {i} [color] color_updates={color_updates} | dense ok={dense_frame_ok} \
             stored={dense_points_stored}"
        );
        log_frame_timing(i, &timing);

        // --- Save the voxelized colored frame cloud (same file name as the input PCD) ---
        let pcd_file_name = pcd_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("cloud_{i}.pcd"));
        let colored_cloud_file = if frame_colored_cloud.is_empty() {
            log::trace!("Frame {i}: no colored points in the frame cloud");
            None
        } else {
            // フレームごとの色付き点群の保存は無効化中。
            // let relative_path = format!("{FRAME_COLORED_CLOUD_SUBDIR}/{pcd_file_name}");
            // let path = format!("{save_dir}/{relative_path}");
            // save_pcd_xyzrgb(&frame_colored_cloud, &path)?;
            // log::debug!(
            //     "Frame {i}: saved colored frame cloud {} voxels → {}",
            //     frame_colored_cloud.len(),
            //     path,
            // );
            // Some(relative_path)
            None
        };

        registration_results.push(FrameRegistrationResult {
            frame_index: i,
            pcd_file_name,
            timestamp: current_frame_start_time,
            lidar: LidarRegistrationResult {
                status: lidar_registration_status.into(),
                rmse_m: final_rmse.filter(|rmse| rmse.is_finite()),
                correspondence_count: final_correspondence_count,
                pose: RegistrationPose::from_matrix(&lidar_registered_pose),
            },
            images: cameras
                .iter()
                .zip(&camera_frames)
                .zip(&visual_alignment_logs)
                .zip(&poses_after_visual)
                .map(
                    |(((camera, camera_frame), log), pose)| ImageRegistrationResult {
                        camera: camera.setup.name.to_string(),
                        status: log.status.clone(),
                        update_applied: log.update_applied,
                        initial_rmse: log.initial_rmse,
                        final_rmse: log.final_rmse,
                        matched_patches: log.matched_patches,
                        image_file_name: camera_frame
                            .metadata
                            .as_ref()
                            .map(|metadata| metadata.file_name.clone()),
                        image_timestamp_sec: camera_frame
                            .metadata
                            .as_ref()
                            .map(|metadata| metadata.timestamp_sec),
                        pose: RegistrationPose::from_matrix(pose),
                    },
                )
                .collect(),
            final_pose: RegistrationPose::from_matrix(&new_global_pose),
            colored_cloud_file,
            colored_cloud_points: frame_colored_cloud.len(),
        });
        // --- Save the voxelized colored frame cloud (same file name as the input PCD) ---

        frame_logs.push(FrameLog {
            frame_index: i,
            timestamp: current_frame_start_time,
            icp_ok,
            rmse: final_rmse.filter(|rmse| rmse.is_finite()),
            correspondence_count: final_correspondence_count,
            correspondence_ratio: final_correspondence_ratio,
            observable_rank: final_observable_rank,
            min_observable_eigenvalue_ratio: final_eigenvalue_ratio,
            icp_translation_correction_m,
            icp_rotation_correction_deg,
            map_updated: map_update_allowed,
            translation_m,
            rotation_deg,
            velocity_m_s: new_velocity.norm(),
            pose_x: new_pos.x,
            pose_y: new_pos.y,
            pose_z: new_pos.z,
            timing,
            cameras: cameras
                .iter()
                .zip(&camera_frames)
                .zip(visual_alignment_logs)
                .zip(coloring_logs)
                .map(
                    |(((camera, camera_frame), visual_alignment), coloring)| CameraFrameLog {
                        camera: camera.setup.name.to_string(),
                        image_file_name: camera_frame
                            .metadata
                            .as_ref()
                            .map(|metadata| metadata.file_name.clone()),
                        image_timestamp_sec: camera_frame
                            .metadata
                            .as_ref()
                            .map(|metadata| metadata.timestamp_sec),
                        visual_alignment,
                        coloring,
                    },
                )
                .collect(),
            color_updates,
            dense_points_stored,
            eskf_update_applied,
            gyro_bias_radps: filter.state.bg.into(),
            accel_bias_mps2: filter.state.ba.into(),
            velocity_mps: new_velocity.into(),
            attitude_std_deg: covariance_summary.attitude_deg,
            position_std_m: covariance_summary.position_m,
            velocity_std_mps: covariance_summary.velocity_mps,
            gyro_bias_std_radps: covariance_summary.gyro_bias_radps,
            accel_bias_std_mps2: covariance_summary.accel_bias_mps2,
            eskf_prior_cost,
        });
        if let Some(frame) = frame_logs.last() {
            log_frame_summary(
                frame,
                &FrameSummaryContext {
                    frame_count,
                    raw_points: source_pcd.len(),
                    local_points: downsampled_source_points_for_local.len(),
                    global_points: downsampled_source_points_for_global.len(),
                    lidar_status: lidar_registration_status,
                    icp_iterations,
                    icp_stop_reason,
                    z_recovery: vertical_recovery_pose,
                },
            );
        }
    }
    let run_time = run_start.elapsed();
    log::info!(
        "Processed {} frames in {:.1} s ({:.2} frames/s)",
        frame_logs.len(),
        run_time.as_secs_f64(),
        frame_logs.len() as f64 / run_time.as_secs_f64().max(f64::EPSILON),
    );

    log_timing_summary(&frame_logs);
    log_rmse_summary(&frame_logs, image_time_offset_sec);
    log_coloring_summary(&frame_logs);

    // --- Save the global voxel maps before and after final plane classification ---
    let min_samples = slam_map.global_voxel_map.config.min_points_per_voxel as u64;

    let min_frames = slam_map
        .global_voxel_map
        .config
        .min_observed_frames_per_voxel as u64;

    // 平面処理前: 従来条件を満たす全観測セルを別ファイルへ保存する。
    let world_map_points_before_plane_filter: Vec<Point3<f32>> = slam_map
        .global_voxel_map
        .voxel_map
        .values()
        .filter(|cell| cell.sample_count >= min_samples && cell.observed_frames >= min_frames)
        .map(|cell| Point3::new(cell.mean.x, cell.mean.y, cell.mean.z))
        .collect();

    let downsampled_world_map_points_before_plane_filter =
        voxel_downsample_points(&world_map_points_before_plane_filter, GLOBAL_MAP_VOXEL_SIZE);
    let world_map_points_before_plane_filter_xyz: Vec<PointXYZ> =
        downsampled_world_map_points_before_plane_filter
            .iter()
            .map(|point| PointXYZ {
                x: point.x,
                y: point.y,
                z: point.z,
            })
            .collect();

    std::fs::create_dir_all(&save_dir)?;
    let world_map_before_plane_filter_path = format!(
        "{}/voxel-{}_world_map_before_plane_filter.pcd",
        save_dir, GLOBAL_MAP_VOXEL_SIZE
    );
    save_pcd_xyz(
        &world_map_points_before_plane_filter_xyz,
        &world_map_before_plane_filter_path,
    )?;
    log::info!(
        "Saved world map before plane filter: {} → {} points → {}",
        world_map_points_before_plane_filter.len(),
        world_map_points_before_plane_filter_xyz.len(),
        world_map_before_plane_filter_path,
    );

    // 平面処理前の色付き点群: before_plane_filter と同じセル条件で、色を持つセルだけを保存する。
    let world_map_rgb_before_plane_filter: Vec<PointXYZRGB> = slam_map
        .global_voxel_map
        .voxel_map
        .values()
        .filter(|cell| {
            cell.sample_count >= min_samples
                && cell.observed_frames >= min_frames
                && cell.mean.coords.iter().all(|value| value.is_finite())
        })
        .filter_map(|cell| cell.rgb.map(|rgb| PointXYZRGB::new(cell.mean, rgb)))
        .collect();

    let world_map_rgb_before_plane_filter_path = format!(
        "{}/voxel-{}_world_map_rgb_before_plane_filter.pcd",
        save_dir, GLOBAL_MAP_VOXEL_SIZE,
    );

    if world_map_rgb_before_plane_filter.is_empty() {
        log::info!("RGB export before plane filter skipped: no colored points");
    } else {
        save_pcd_xyzrgb(
            &world_map_rgb_before_plane_filter,
            &world_map_rgb_before_plane_filter_path,
        )?;
        log::info!(
            "Saved colored world map before plane filter: {} / {} points → {}",
            world_map_rgb_before_plane_filter.len(),
            world_map_points_before_plane_filter.len(),
            world_map_rgb_before_plane_filter_path,
        );
    }

    // 終端処理: 遅延キューの状態に依存せず、現在の全累積点で全セルを再判定する。
    let final_surface_start = Instant::now();
    let final_surface_stats = slam_map
        .global_voxel_map
        .classify_all_surface_voxels(&surface_filter_config);
    let final_surface_time = final_surface_start.elapsed();
    log::info!(
        "Final surface classification: evaluated={}, planar={}, non_planar={}, unknown={} \
         in {:.1} ms",
        final_surface_stats.evaluated,
        final_surface_stats.planar,
        final_surface_stats.non_planar,
        final_surface_stats.unknown,
        duration_ms(final_surface_time),
    );

    let planar_world_map_rgb: Vec<PointXYZRGB> = slam_map
        .global_voxel_map
        .voxel_map
        .values()
        .filter(|cell| {
            cell.sample_count >= min_samples
                && cell.observed_frames >= min_frames
                && cell.surface_status == SurfaceStatus::Planar
                && cell.mean.coords.iter().all(|value| value.is_finite())
        })
        .filter_map(|cell| cell.rgb.map(|rgb| PointXYZRGB::new(cell.mean, rgb)))
        .collect();

    let planar_world_map_rgb_path = format!(
        "{}/voxel-{}_world_map_rgb.pcd",
        save_dir, GLOBAL_MAP_VOXEL_SIZE,
    );

    if planar_world_map_rgb.is_empty() {
        log::info!("RGB export skipped: no colored planar points");
    } else {
        save_pcd_xyzrgb(&planar_world_map_rgb, &planar_world_map_rgb_path)?;

        log::info!(
            "Saved colored planar world map: {} points → {}",
            planar_world_map_rgb.len(),
            planar_world_map_rgb_path,
        );
    }

    // 最終の色付き点群（リアルタイム表示と同じ細かさ。区画ごとに 1 回の訪問の点だけ）。
    let dense_build_start = Instant::now();
    let dense_result = dense_color_map.build();
    // 区画ごとの訪問選択だけの時間（PCD の書き出しは含めない）。
    let dense_build_time = dense_build_start.elapsed();
    let dense_summary = dense_result.summary;
    let dense_world_map_rgb_path = format!(
        "{}/voxel-{}_world_map_rgb_dense.pcd",
        save_dir, GLOBAL_MAP_VOXEL_SIZE,
    );
    if dense_result.points.is_empty() {
        log::info!("Dense RGB export skipped: no colored points");
    } else {
        let dense_world_map_rgb: Vec<PointXYZRGB> = dense_result
            .points
            .iter()
            .map(|point| PointXYZRGB {
                x: point.x,
                y: point.y,
                z: point.z,
                rgb: point.rgb,
            })
            .collect();
        save_pcd_xyzrgb(&dense_world_map_rgb, &dense_world_map_rgb_path)?;
        log::info!(
            "Saved dense colored world map: {} points ({} from the best visit of each tile, \
             {} filling cells missing from it) in {} cells, {} tiles; buffered {} points from \
             {} frames; built in {:.1} ms → {}",
            dense_summary.points,
            dense_summary.primary_points,
            dense_summary.fill_points,
            dense_summary.cells,
            dense_summary.tiles,
            dense_summary.buffered_points,
            dense_summary.frames,
            duration_ms(dense_build_time),
            dense_world_map_rgb_path,
        );
        if DENSE_COLOR_SAVE_FRAME_INDEX {
            let path = format!(
                "{}/voxel-{}_world_map_rgb_dense_frames.pcd",
                save_dir, GLOBAL_MAP_VOXEL_SIZE,
            );
            save_pcd_xyzrgb_frame(&dense_result.points, &path)?;
            log::info!("Saved dense colored world map with frame indices → {path}");
        }
    }

    let planar_world_map_points: Vec<Point3<f32>> = slam_map
        .global_voxel_map
        .voxel_map
        .values()
        .filter(|cell| {
            cell.sample_count >= min_samples
                && cell.observed_frames >= min_frames
                && cell.surface_status == SurfaceStatus::Planar
        })
        .map(|cell| Point3::new(cell.mean.x, cell.mean.y, cell.mean.z))
        .collect();

    let downsampled_planar_world_map_points =
        voxel_downsample_points(&planar_world_map_points, GLOBAL_MAP_VOXEL_SIZE);
    let planar_world_map_points_xyz: Vec<PointXYZ> = downsampled_planar_world_map_points
        .iter()
        .map(|point| PointXYZ {
            x: point.x,
            y: point.y,
            z: point.z,
        })
        .collect();

    // 既存ファイル名は平面処理後の最終マップとして維持する。
    let planar_world_map_path =
        format!("{}/voxel-{}_world_map.pcd", save_dir, GLOBAL_MAP_VOXEL_SIZE);
    save_pcd_xyz(&planar_world_map_points_xyz, &planar_world_map_path)?;
    log::info!(
        "Saved planar world map: {} → {} points → {}",
        planar_world_map_points.len(),
        planar_world_map_points_xyz.len(),
        planar_world_map_path,
    );
    // --- Save the global voxel maps before and after final plane classification ---

    // --- Save per-frame ICP logs to JSON ---
    let frame_logs_path = format!("{}/frame_logs.json", save_dir);
    let frame_logs_json = serde_json::to_string_pretty(&frame_logs)?;
    std::fs::write(&frame_logs_path, &frame_logs_json)?;
    log::info!(
        "Saved frame logs: {} frames → {}",
        frame_logs.len(),
        frame_logs_path
    );
    // --- Save per-frame ICP logs to JSON ---

    // --- Save per-frame registration results (LiDAR / image pose and RMSE) to JSON ---
    let registration_results_path = format!("{}/registration_results.json", save_dir);
    let registration_results_json = serde_json::to_string_pretty(&registration_results)?;
    std::fs::write(&registration_results_path, &registration_results_json)?;
    log::info!(
        "Saved registration results: {} frames → {} (colored frame clouds → {})",
        registration_results.len(),
        registration_results_path,
        frame_cloud_dir,
    );
    // --- Save per-frame registration results (LiDAR / image pose and RMSE) to JSON ---

    Ok(())
}

#[inline]
fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

/// フレームごとの要約（info）に使う値のうち、`FrameLog` に入っていないもの。
struct FrameSummaryContext<'a> {
    frame_count: usize,
    raw_points: usize,
    local_points: usize,
    global_points: usize,
    /// "ok" / "rejected" / "skipped"
    lidar_status: &'a str,
    icp_iterations: usize,
    icp_stop_reason: &'a str,
    z_recovery: bool,
}

/// 1 フレームの結果を表示する（info）。
///
/// 1 行目は処理時間と点数、2 行目は LiDAR 位置合わせ、続いてカメラごとに画像位置合わせと
/// 色付けを 1 行ずつ、最後に全カメラをまとめた地図の色の更新。
/// 2 行目以降は `|` 区切りの列をそろえてあり、RMSE などを縦に見比べられる。
fn log_frame_summary(frame: &FrameLog, context: &FrameSummaryContext) {
    if !log::log_enabled!(log::Level::Info) {
        return;
    }
    let timing = &frame.timing;
    log::info!(
        "Frame {} [{}/{}] | processing {:>6.1} ms, file I/O {:>5.1} ms | \
         points {} -> local {}, global {} | v {:.2} m/s",
        frame.frame_index,
        frame.frame_index + 1,
        context.frame_count,
        timing.processing_total_ms,
        timing.load_pcd_ms + timing.load_image_ms,
        context.raw_points,
        context.local_points,
        context.global_points,
        frame.velocity_m_s,
    );

    // LiDAR（Point-to-Plane ICP）。RMSE [m]、補正量は IMU 予測からの差。
    let lidar_rmse = frame.rmse.map_or_else(
        || "RMSE -".to_string(),
        |rmse| format!("RMSE {rmse:>8.5} m"),
    );
    let lidar_correspondences = if context.lidar_status == "skipped" {
        "-".to_string()
    } else {
        format!(
            "corr {:>5} ({:>4.1}%) rank {}",
            frame.correspondence_count,
            frame.correspondence_ratio * 100.0,
            frame.observable_rank,
        )
    };
    let lidar_iterations = format!(
        "iter {} {}{}",
        context.icp_iterations,
        context.icp_stop_reason,
        if context.z_recovery {
            " +z_recovery"
        } else {
            ""
        },
    );
    let lidar_correction = if frame.icp_ok {
        format!(
            "correction {:.4} m {:.3} deg",
            frame.icp_translation_correction_m, frame.icp_rotation_correction_deg,
        )
    } else {
        "correction -".to_string()
    };
    log::info!(
        "  {:<13} {:<10} {:<22} | {:<25} | {:<24} | {}",
        "LiDAR",
        context.lidar_status,
        lidar_rmse,
        lidar_correspondences,
        lidar_iterations,
        lidar_correction,
    );

    for camera in &frame.cameras {
        // 画像位置合わせ。RMSE は輝度 0..255（パッチ平均除去後）、補正量は反映したときだけ。
        let visual = &camera.visual_alignment;
        let image_rmse = match (visual.initial_rmse, visual.final_rmse) {
            (Some(initial), Some(final_rmse)) => {
                format!("RMSE {initial:>6.2} -> {final_rmse:>6.2}")
            }
            (Some(initial), None) => format!("RMSE {initial:>6.2}"),
            _ => "RMSE -".to_string(),
        };
        let image_patches = if visual.matched_patches == 0 && visual.visible_patches == 0 {
            "-".to_string()
        } else {
            format!(
                "patches {}/{} occl {}",
                visual.matched_patches, visual.visible_patches, visual.occluded_patches,
            )
        };
        let image_keyframe = match visual.keyframe_frame_index {
            Some(index) => format!(
                "KF #{index} age {}{}",
                visual.keyframe_age_frames,
                visual
                    .visible_ratio
                    .map_or_else(String::new, |ratio| format!(" vis {ratio:.2}")),
            ),
            None => "KF -".to_string(),
        };
        let image_correction = if visual.update_applied {
            format!(
                "correction {:.4} m {:.3} deg",
                visual.translation_correction_m, visual.rotation_correction_deg,
            )
        } else {
            "correction -".to_string()
        };
        let keyframe_event = if visual.keyframe_event == "none" {
            String::new()
        } else {
            format!(" | KF {}", visual.keyframe_event)
        };
        log::info!(
            "  {:<13} {:<10} {:<22} | {:<25} | {:<24} | {}{}",
            format!("{} image", camera.camera),
            visual.status,
            image_rmse,
            image_patches,
            image_keyframe,
            image_correction,
            keyframe_event,
        );

        // GlobalMap の色付け（ベストビュー方式）。merged は 2 台の観測をまとめて残った数。
        let coloring = &camera.coloring;
        log::info!(
            "  {:<13} {:<10} {:<22} | {:<25} | {:<24} | exposure {} blur {} px",
            format!("{} color", camera.camera),
            coloring.status,
            format!(
                "obs {:>5} / cand {:>5}",
                coloring.observations, coloring.candidates
            ),
            format!("merged {:>5}", coloring.merged_observations),
            format!(
                "|w| {} deg/s",
                format_optional(coloring.angular_speed_deg_s, 1)
            ),
            format_optional(coloring.exposure_ratio, 3),
            format_optional(coloring.median_blur_px, 2),
        );
    }

    // 全カメラをまとめた GlobalMap の色の更新と、最終の色付き点群に貯めた点。
    log::info!(
        "  {:<13} GlobalMap color updates {} | dense +{}",
        "map",
        frame.color_updates,
        frame.dense_points_stored,
    );
}

type TimingField = fn(&FrameTiming) -> f64;

/// フレーム処理の段階（互いに重ならない。処理の順）。段階の合計と `total_with_file_io_ms`
/// の差は、どの段階にも入らない時間（ログ出力や結果の記録など）として別に表示する。
const FRAME_TIMING_STAGES: [(&str, TimingField); 15] = [
    ("load_pcd", |t| t.load_pcd_ms),
    ("load_image", |t| t.load_image_ms),
    ("timestamps", |t| t.timestamps_ms),
    ("imu_predict", |t| t.imu_predict_ms),
    ("rotation_trajectory", |t| t.rotation_trajectory_ms),
    ("deskew", |t| t.deskew_ms),
    ("downsample", |t| t.downsample_ms),
    ("icp", |t| t.icp_ms),
    ("visual_alignment", |t| t.visual_alignment_ms),
    ("pose_update", |t| t.pose_update_ms),
    ("global_filter", |t| t.global_filter_ms),
    ("global_map_update", |t| t.global_map_update_ms),
    ("delayed_surface", |t| t.delayed_surface_ms),
    ("local_map_update", |t| t.local_map_update_ms),
    ("coloring", |t| t.coloring_ms),
];

/// `icp_ms` の内訳。
const ICP_TIMING_DETAILS: [(&str, TimingField); 4] = [
    ("correspondence_search", |t| t.icp_correspondence_search_ms),
    ("linear_system", |t| t.icp_linear_system_ms),
    ("solver", |t| t.icp_solver_ms),
    ("other", |t| t.icp_other_ms),
];

/// `coloring_ms` の内訳。
const COLORING_TIMING_DETAILS: [(&str, TimingField); 7] = [
    ("image_select", |t| t.coloring_image_select_ms),
    ("image_pose", |t| t.coloring_image_pose_ms),
    ("projection", |t| t.coloring_projection_ms),
    ("colorize", |t| t.coloring_colorize_ms),
    ("global_rgb", |t| t.coloring_global_rgb_ms),
    ("frame_cloud", |t| t.coloring_frame_cloud_ms),
    ("dense_map", |t| t.coloring_dense_map_ms),
];

/// どの段階にも入らない時間 [ms]。
fn untracked_ms(timing: &FrameTiming) -> f64 {
    let staged: f64 = FRAME_TIMING_STAGES.iter().map(|(_, get)| get(timing)).sum();
    (timing.total_with_file_io_ms - staged).max(0.0)
}

fn format_timing_fields(timing: &FrameTiming, fields: &[(&str, TimingField)]) -> String {
    fields
        .iter()
        .map(|(name, get)| format!("{name}={:.3}", get(timing)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// フレームごとの処理時間の内訳（debug）。
fn log_frame_timing(frame_index: usize, timing: &FrameTiming) {
    if !log::log_enabled!(log::Level::Debug) {
        return;
    }
    log::debug!(
        "Frame {frame_index} [time] total={:.3} processing={:.3} untracked={:.3} | {} [ms]",
        timing.total_with_file_io_ms,
        timing.processing_total_ms,
        untracked_ms(timing),
        format_timing_fields(timing, &FRAME_TIMING_STAGES),
    );
    log::debug!(
        "Frame {frame_index} [time] icp: {} | coloring: {} [ms]",
        format_timing_fields(timing, &ICP_TIMING_DETAILS),
        format_timing_fields(timing, &COLORING_TIMING_DETAILS),
    );
}

#[derive(Debug, Clone, Copy)]
struct ValueStats {
    mean: f64,
    median: f64,
    max: f64,
}

/// 値列の mean / median / max を返す（空なら None）。
fn value_stats(values: &[f64]) -> Option<ValueStats> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 0 {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    };
    Some(ValueStats {
        mean: sorted.iter().sum::<f64>() / sorted.len() as f64,
        median,
        max: sorted[sorted.len() - 1],
    })
}

fn format_value_stats(values: &[f64], precision: usize) -> String {
    match value_stats(values) {
        Some(ValueStats { mean, median, max }) => format!(
            "n={:<5} mean={mean:.precision$} median={median:.precision$} max={max:.precision$}",
            values.len()
        ),
        None => format!("n={:<5} (no data)", values.len()),
    }
}

/// 全フレームの LiDAR 位置合わせ RMSE と、カメラごとの画像位置合わせ RMSE を集計表示する。
/// 最後の `Image time offset evaluation:` 行は、オフセット掃引で比較するための 1 行要約。
fn log_rmse_summary(frame_logs: &[FrameLog], image_time_offset_sec: f64) {
    if frame_logs.is_empty() {
        return;
    }
    // camera が None なら全カメラ分をまとめて集める。
    let collect = |camera: Option<&str>,
                   applied_only: bool,
                   get: fn(&VisualAlignmentLog) -> Option<f64>|
     -> Vec<f64> {
        frame_logs
            .iter()
            .flat_map(|log| log.cameras.iter())
            .filter(|log| camera.is_none_or(|name| log.camera == name))
            .map(|log| &log.visual_alignment)
            .filter(|visual| !applied_only || visual.update_applied)
            .filter_map(get)
            .filter(|value| value.is_finite())
            .collect()
    };
    let lidar_all: Vec<f64> = frame_logs
        .iter()
        .filter_map(|log| log.rmse)
        .map(f64::from)
        .collect();
    let lidar_ok: Vec<f64> = frame_logs
        .iter()
        .filter(|log| log.icp_ok)
        .filter_map(|log| log.rmse)
        .map(f64::from)
        .collect();

    log::info!(
        "RMSE summary for {} frames (image time offset {:+.3} ms)",
        frame_logs.len(),
        image_time_offset_sec * 1000.0,
    );
    log::info!(
        "  LiDAR ICP [m] final (all evaluated) {}",
        format_value_stats(&lidar_all, 5)
    );
    log::info!(
        "  LiDAR ICP [m] final (icp_ok)        {}",
        format_value_stats(&lidar_ok, 5)
    );

    for setup in &CAMERAS {
        let camera = Some(setup.name);
        log::info!("  {} image alignment [gray 0..255]:", setup.name);
        let rows = [
            (
                "initial (all evaluated)",
                collect(camera, false, |v| v.initial_rmse),
            ),
            (
                "final (all evaluated)",
                collect(camera, false, |v| v.final_rmse),
            ),
            (
                "initial (update applied)",
                collect(camera, true, |v| v.initial_rmse),
            ),
            (
                "final (update applied)",
                collect(camera, true, |v| v.final_rmse),
            ),
        ];
        for (label, values) in rows {
            log::info!("    {label:<24} {}", format_value_stats(&values, 3));
        }

        let mut status_counts: std::collections::BTreeMap<&str, usize> = Default::default();
        for log in frame_logs.iter().flat_map(|log| log.cameras.iter()) {
            if log.camera == setup.name {
                *status_counts
                    .entry(log.visual_alignment.status.as_str())
                    .or_default() += 1;
            }
        }
        let status_text = status_counts
            .iter()
            .map(|(status, count)| format!("{status}={count}"))
            .collect::<Vec<_>>()
            .join(", ");
        log::info!("    status: {status_text}");
        log::info!(
            "    correction (applied): translation [m] {} | rotation [deg] {}",
            format_value_stats(
                &collect(camera, true, |v| Some(v.translation_correction_m)),
                5
            ),
            format_value_stats(
                &collect(camera, true, |v| Some(v.rotation_correction_deg)),
                4
            ),
        );
    }

    // オフセット掃引用の 1 行要約（key=value, 欠損は nan）。image_* は全カメラをまとめた値、
    // <camera>_image_* はカメラごとの値。
    let mean = |values: &[f64]| value_stats(values).map_or(f64::NAN, |s| s.mean);
    let median = |values: &[f64]| value_stats(values).map_or(f64::NAN, |s| s.median);
    let visual_initial = collect(None, false, |v| v.initial_rmse);
    let visual_final = collect(None, false, |v| v.final_rmse);
    let visual_applied_final = collect(None, true, |v| v.final_rmse);
    let translation = collect(None, true, |v| Some(v.translation_correction_m));
    let rotation = collect(None, true, |v| Some(v.rotation_correction_deg));
    let per_camera = CAMERAS
        .iter()
        .map(|setup| {
            let camera = Some(setup.name);
            let initial = collect(camera, false, |v| v.initial_rmse);
            let applied = collect(camera, true, |v| v.final_rmse);
            format!(
                " {name}_image_initial_rmse_mean={:.4} {name}_image_initial_rmse_median={:.4} \
                 {name}_image_final_rmse_mean={:.4} {name}_image_evaluated={} \
                 {name}_image_applied={}",
                mean(&initial),
                median(&initial),
                mean(&collect(camera, false, |v| v.final_rmse)),
                initial.len(),
                applied.len(),
                name = setup.name,
            )
        })
        .collect::<String>();
    log::info!(
        "Image time offset evaluation: offset_ms={:.3} lidar_rmse_mean_m={:.6} \
         lidar_rmse_median_m={:.6} image_initial_rmse_mean={:.4} image_initial_rmse_median={:.4} \
         image_final_rmse_mean={:.4} image_evaluated={} image_applied={} \
         correction_t_median_m={:.6} correction_t_mean_m={:.6} \
         correction_r_median_deg={:.5} correction_r_mean_deg={:.5}{per_camera}",
        image_time_offset_sec * 1000.0,
        mean(&lidar_ok),
        median(&lidar_ok),
        mean(&visual_initial),
        median(&visual_initial),
        mean(&visual_final),
        visual_initial.len(),
        visual_applied_final.len(),
        median(&translation),
        mean(&translation),
        median(&rotation),
        mean(&rotation),
    );
}

fn format_optional(value: Option<f64>, precision: usize) -> String {
    value.map_or_else(|| "-".to_string(), |value| format!("{value:.precision$}"))
}

/// カメラごとに、色付けしたフレーム数と色付けしなかった理由の内訳、露光比・ブレ量の分布を表示する。
fn log_coloring_summary(frame_logs: &[FrameLog]) {
    if frame_logs.is_empty() {
        return;
    }
    log::info!("Coloring summary for {} frames:", frame_logs.len());
    for setup in &CAMERAS {
        let logs: Vec<&ColoringLog> = frame_logs
            .iter()
            .flat_map(|log| log.cameras.iter())
            .filter(|log| log.camera == setup.name)
            .map(|log| &log.coloring)
            .collect();
        let mut status_counts: std::collections::BTreeMap<&str, usize> = Default::default();
        for log in &logs {
            *status_counts.entry(log.status.as_str()).or_default() += 1;
        }
        let colored = status_counts.get("colored").copied().unwrap_or(0);
        let status_text = status_counts
            .iter()
            .map(|(status, count)| format!("{status}={count}"))
            .collect::<Vec<_>>()
            .join(", ");
        log::info!(
            "  {}: colored {colored} / {} frames ({:.1}%) | {status_text}",
            setup.name,
            frame_logs.len(),
            colored as f64 / frame_logs.len() as f64 * 100.0,
        );
        let collect = |get: fn(&ColoringLog) -> Option<f64>| -> Vec<f64> {
            logs.iter()
                .filter_map(|log| get(log))
                .filter(|value| value.is_finite())
                .collect()
        };
        log::info!(
            "    exposure ratio (all evaluated): {} | median blur [px]: {} | |w| [deg/s]: {}",
            format_value_stats(&collect(|c| c.exposure_ratio), 3),
            format_value_stats(&collect(|c| c.median_blur_px), 2),
            format_value_stats(&collect(|c| c.angular_speed_deg_s), 1),
        );
        log::info!(
            "    observations used for GlobalMap (after merging cameras): {}",
            logs.iter()
                .map(|log| log.merged_observations)
                .sum::<usize>(),
        );
    }
    let updates: usize = frame_logs.iter().map(|log| log.color_updates).sum();
    log::info!("  GlobalMap color updates (total over frames): {updates}");
    log::info!(
        "  dense color map: buffered {} points from {} frames",
        frame_logs
            .iter()
            .map(|log| log.dense_points_stored)
            .sum::<usize>(),
        frame_logs
            .iter()
            .filter(|log| log.dense_points_stored > 0)
            .count(),
    );
}

#[derive(Debug, Clone, Copy, Default)]
struct TimingStats {
    mean_ms: f64,
    p95_ms: f64,
    max_ms: f64,
}

/// 全フレームの処理時間を表で表示する。
///
/// share は、上 2 行と段階の行がフレーム全体（ファイル I/O 込み）に対する割合、
/// 内訳の行は親の段階（icp / coloring）に対する割合。
fn log_timing_summary(frame_logs: &[FrameLog]) {
    if frame_logs.is_empty() {
        return;
    }
    let row = |label: &str, stats: TimingStats, reference_mean_ms: f64| {
        let share = if reference_mean_ms > 0.0 {
            stats.mean_ms / reference_mean_ms * 100.0
        } else {
            0.0
        };
        log::info!(
            "  {label:<34} {:>9.3} {:>9.3} {:>9.3} {:>6.1}%",
            stats.mean_ms,
            stats.p95_ms,
            stats.max_ms,
            share,
        );
    };
    let ranked = |fields: &[(&'static str, TimingField)]| -> Vec<(&'static str, TimingStats)> {
        let mut stats: Vec<(&'static str, TimingStats)> = fields
            .iter()
            .map(|(name, get)| (*name, timing_stats(frame_logs, *get)))
            .collect();
        stats.sort_by(|left, right| right.1.mean_ms.total_cmp(&left.1.mean_ms));
        stats
    };

    let total = timing_stats(frame_logs, |t| t.total_with_file_io_ms);
    let processing = timing_stats(frame_logs, |t| t.processing_total_ms);
    log::info!("Timing summary for {} frames [ms]:", frame_logs.len());
    log::info!(
        "  {:<34} {:>9} {:>9} {:>9} {:>7}",
        "",
        "mean",
        "p95",
        "max",
        "share"
    );
    row("frame total (with file I/O)", total, total.mean_ms);
    row("processing (without file I/O)", processing, total.mean_ms);

    log::info!("  stages, slowest first:");
    for (rank, (name, stats)) in ranked(&FRAME_TIMING_STAGES).into_iter().enumerate() {
        row(&format!("{:>2}. {name}", rank + 1), stats, total.mean_ms);
    }
    row(
        "    untracked (logging etc.)",
        timing_stats(frame_logs, untracked_ms),
        total.mean_ms,
    );

    let icp_mean_ms = timing_stats(frame_logs, |t| t.icp_ms).mean_ms;
    log::info!("  icp breakdown (share of icp):");
    for (name, stats) in ranked(&ICP_TIMING_DETAILS) {
        row(&format!("    {name}"), stats, icp_mean_ms);
    }

    let coloring_mean_ms = timing_stats(frame_logs, |t| t.coloring_ms).mean_ms;
    log::info!("  coloring breakdown (share of coloring):");
    for (name, stats) in ranked(&COLORING_TIMING_DETAILS) {
        row(&format!("    {name}"), stats, coloring_mean_ms);
    }
}

/// mean / p95（nearest-rank）/ max。非有限値は除く。
fn timing_stats(frame_logs: &[FrameLog], get: TimingField) -> TimingStats {
    let mut values: Vec<f64> = frame_logs
        .iter()
        .map(|frame| get(&frame.timing))
        .filter(|value| value.is_finite())
        .collect();
    if values.is_empty() {
        return TimingStats::default();
    }
    values.sort_by(f64::total_cmp);
    let p95_index = ((values.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(values.len() - 1);

    TimingStats {
        mean_ms: values.iter().sum::<f64>() / values.len() as f64,
        p95_ms: values[p95_index],
        max_ms: values[values.len() - 1],
    }
}

fn pose_correction_magnitudes(
    reference_r: &Matrix3<f32>,
    reference_t: &Vector3<f32>,
    candidate_r: &Matrix3<f32>,
    candidate_t: &Vector3<f32>,
) -> (f32, f32) {
    let translation_m = (candidate_t - reference_t).norm();
    let delta_r = candidate_r * reference_r.transpose();
    let rotation_deg = ((delta_r.trace() - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    (translation_m, rotation_deg)
}

fn retain_world_z_translation(delta: &Vector6f) -> Vector6f {
    let mut vertical_delta = Vector6f::zeros();
    vertical_delta[5] = delta[5];
    vertical_delta
}

/// Airy-96内蔵IMU座標からAiry-96 LiDAR座標への回転を返す。
fn make_imu_to_airy96_rotation() -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(
        IMU_TO_AIRY96_QUAT_W,
        IMU_TO_AIRY96_QUAT_X,
        IMU_TO_AIRY96_QUAT_Y,
        IMU_TO_AIRY96_QUAT_Z,
    ))
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use nalgebra::{Matrix3, Vector3};

    use super::{
        CAMERAS, CommandLineAction, DEFAULT_IMAGE_TIME_OFFSET_SEC, IMU, ImageFrameMetadata,
        apply_image_time_offset, count_imu_samples_in_time_range, make_imu_to_airy96_rotation,
        parse_command_line, retain_world_z_translation, value_stats,
    };

    fn imu_sample(timestamp: f64) -> IMU {
        IMU {
            timestamp,
            angular_velocity: [0.0; 3],
            linear_acceleration: [0.0; 3],
        }
    }

    fn parse_args(args: &[&str]) -> anyhow::Result<CommandLineAction> {
        parse_command_line(args.iter().map(OsString::from))
    }

    #[test]
    fn vertical_recovery_discards_rotation_and_xy_translation() {
        let delta = colored_lidar_slam_airy96::icp::Vector6f::new(1.0, 2.0, 3.0, 4.0, 5.0, -0.45);

        assert_eq!(
            retain_world_z_translation(&delta),
            colored_lidar_slam_airy96::icp::Vector6f::new(0.0, 0.0, 0.0, 0.0, 0.0, -0.45)
        );
    }

    #[test]
    fn command_line_defaults() {
        let CommandLineAction::Run(options) = parse_args(&[]).unwrap() else {
            panic!("expected run action");
        };
        assert!(options.visual_alignment_enabled);
        assert_eq!(options.image_time_offset_sec, DEFAULT_IMAGE_TIME_OFFSET_SEC);
        assert_eq!(options.output_tag, None);
    }

    #[test]
    fn command_line_can_disable_visual_alignment_for_comparison() {
        let CommandLineAction::Run(options) = parse_args(&["--no-visual-alignment"]).unwrap()
        else {
            panic!("expected run action");
        };
        assert!(!options.visual_alignment_enabled);
    }

    #[test]
    fn command_line_no_longer_selects_a_lidar_model() {
        // 入力は Airy-96 だけ（パスは main.rs の定数で指定する）。
        assert!(parse_args(&["--lidar", "avia"]).is_err());
        assert!(matches!(
            parse_args(&["--help"]),
            Ok(CommandLineAction::Help)
        ));
    }

    #[test]
    fn command_line_sets_image_time_offset_and_output_tag() {
        let CommandLineAction::Run(options) = parse_args(&[
            "--image-time-offset",
            "-0.02",
            "--output-tag",
            "offset_m20ms",
        ])
        .unwrap() else {
            panic!("expected run action");
        };
        assert_eq!(options.image_time_offset_sec, -0.02);
        assert_eq!(options.output_tag.as_deref(), Some("offset_m20ms"));

        let CommandLineAction::Run(options) =
            parse_args(&["--image-time-offset=0", "--output-tag=a+10ms"]).unwrap()
        else {
            panic!("expected run action");
        };
        assert_eq!(options.image_time_offset_sec, 0.0);
        assert_eq!(options.output_tag.as_deref(), Some("a+10ms"));
    }

    #[test]
    fn command_line_rejects_invalid_image_time_offset_and_output_tag() {
        for args in [
            &["--image-time-offset"][..],
            &["--image-time-offset", "abc"],
            &["--image-time-offset", "NaN"],
            &["--image-time-offset", "100"],
            &["--output-tag", "../x"],
            &["--output-tag", ""],
        ] {
            assert!(parse_args(args).is_err(), "{args:?} must fail");
        }
    }

    #[test]
    fn image_time_offset_shifts_every_timestamp() {
        let frame = |timestamp_sec: f64| -> ImageFrameMetadata {
            serde_json::from_value(serde_json::json!({
                "frame_index": 0, "file_name": "x.png", "timestamp_ns": 0,
                "timestamp_sec": timestamp_sec, "stamp": {"sec": 0, "nanosec": 0},
                "frame_id": "camera", "width": 960, "height": 600,
                "source_encoding": "rgb8", "source_step": 2880
            }))
            .unwrap()
        };
        let mut frames = vec![frame(1.0), frame(2.5)];
        apply_image_time_offset(&mut frames, 0.1);
        assert!((frames[0].timestamp_sec - 1.1).abs() < 1e-12);
        assert!((frames[1].timestamp_sec - 2.6).abs() < 1e-12);
    }

    #[test]
    fn value_stats_reports_mean_median_and_max() {
        let stats = value_stats(&[3.0, 1.0, 2.0, 10.0]).unwrap();
        assert!((stats.mean - 4.0).abs() < 1e-12);
        assert!((stats.median - 2.5).abs() < 1e-12);
        assert_eq!(stats.max, 10.0);
        assert!(value_stats(&[]).is_none());
    }

    #[test]
    fn counts_imu_samples_inside_inclusive_point_cloud_interval() {
        let imu_data = [
            imu_sample(0.9),
            imu_sample(1.0),
            imu_sample(1.5),
            imu_sample(2.0),
            imu_sample(2.1),
        ];

        assert_eq!(count_imu_samples_in_time_range(&imu_data, 1.0, 2.0), 3);
        assert_eq!(count_imu_samples_in_time_range(&imu_data, 3.0, 4.0), 0);
        assert_eq!(count_imu_samples_in_time_range(&imu_data, 2.0, 1.0), 0);
    }

    #[test]
    fn imu_to_airy96_rotation_is_a_proper_rotation() {
        let rotation = make_imu_to_airy96_rotation();
        let v = Vector3::new(0.3, -0.4, 0.5);
        assert!(((rotation * v).norm() - v.norm()).abs() < 1e-12);
    }

    /// 設定どおりの取り付け: camera1 は正面から見て左（−y）・外向き 30°・上向き 30°、
    /// camera2 は正面から見て右（+y）・外向き 30°・上向き 27°。どちらも前方 2 cm、
    /// レーザー中心（台座から 45.32 mm）の 1 cm 上。
    #[test]
    fn camera_setups_match_the_measured_rig() {
        let [camera1, camera2] = &CAMERAS;
        assert_eq!((camera1.name, camera2.name), ("camera1", "camera2"));
        assert_ne!(camera1.image_dir, camera2.image_dir);
        assert_ne!(camera1.frames_json, camera2.frames_json);

        let axis = |camera: &super::CameraSetup| {
            let transform = camera.camera_from_lidar();
            let rotation: Matrix3<f64> = transform.fixed_view::<3, 3>(0, 0).into_owned();
            let position = -(rotation.transpose() * transform.fixed_view::<3, 1>(0, 3));
            (rotation.transpose() * Vector3::z(), position)
        };
        let (axis1, position1) = axis(camera1);
        let (axis2, position2) = axis(camera2);
        assert!((position1 - Vector3::new(0.020, -0.067, 0.05532)).norm() < 1e-9);
        assert!((position2 - Vector3::new(0.020, 0.070, 0.05532)).norm() < 1e-9);
        // 前向き、外向き（camera1 は −y、camera2 は +y）、上向き
        assert!(axis1.x > 0.7 && axis1.y < -0.4 && (axis1.z - 0.5).abs() < 1e-9);
        assert!(
            axis2.x > 0.7 && axis2.y > 0.4 && (axis2.z - 27f64.to_radians().sin()).abs() < 1e-9
        );
        // 水平方向の向き（ヨー）は ±30°
        assert!((axis1.y.atan2(axis1.x).to_degrees() + 30.0).abs() < 1e-9);
        assert!((axis2.y.atan2(axis2.x).to_degrees() - 30.0).abs() < 1e-9);
    }
}
