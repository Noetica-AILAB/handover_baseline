#include "pc_processor/pc_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#ifdef __linux__
#include <sched.h>
#endif

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace pc_processor
{

// ---- CameraIntrinsics ---------------------------------------------------

CameraIntrinsics CameraIntrinsics::fromCameraInfo(const sensor_msgs::msg::CameraInfo & info)
{
  CameraIntrinsics k;
  k.fx = static_cast<float>(info.k[0]);
  k.fy = static_cast<float>(info.k[4]);
  k.cx = static_cast<float>(info.k[2]);
  k.cy = static_cast<float>(info.k[5]);
  return k;
}

// ---- 资源预算与零自旋工作线程池 -----------------------------------------

namespace
{
// 单线程最小像素与行块预算：76800 像素（如 640x120，约 384KB 输入）贴合单核 L2 缓存，
// 确保单线程有效计算耗时远大于条件变量唤醒开销，避免细粒度切分引发缓存抖动。
constexpr size_t kMinPixelsPerThread = 76800;
constexpr size_t kMinRowsPerThread = 64;
constexpr int kAutoMaxThreadsCap = 8;
}  // namespace

int queryAvailableCpuCores()
{
#ifdef __linux__
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  if (sched_getaffinity(0, sizeof(cpu_set_t), &cpuset) == 0) {
    const int count = CPU_COUNT(&cpuset);
    if (count > 0) {
      return count;
    }
  }
#endif
  const unsigned int hw = std::thread::hardware_concurrency();
  return hw > 0 ? static_cast<int>(hw) : 1;
}

int computeOptimalThreads(uint32_t width, uint32_t height, int configured_max_threads)
{
  const int avail_cores = queryAvailableCpuCores();
  // 为同机相机驱动、双目推理、YOLO、机械臂控制等节点预留核心余量
  const int hw_budget = (configured_max_threads > 0)
    ? std::clamp(configured_max_threads, 1, avail_cores)
    : std::clamp(avail_cores / 4, 1, kAutoMaxThreadsCap);

  if (width == 0 || height == 0) {
    return hw_budget;
  }

  const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  const size_t by_pixels = std::max<size_t>(1, total_pixels / kMinPixelsPerThread);
  const size_t by_rows = std::max<size_t>(1, static_cast<size_t>(height) / kMinRowsPerThread);
  const int workload_cap = static_cast<int>(std::min(by_pixels, by_rows));

  return std::clamp(std::min(hw_budget, workload_cap), 1, hw_budget);
}

PassiveWorkerPool::PassiveWorkerPool(int num_threads)
{
  resize(num_threads);
}

PassiveWorkerPool::~PassiveWorkerPool()
{
  shutdown();
}

void PassiveWorkerPool::resize(int num_threads)
{
  const int target = std::max(1, num_threads);
  if (target == num_threads_ &&
      workers_.size() == static_cast<size_t>(target - 1))
  {
    return;
  }
  shutdown();
  num_threads_ = target;
  if (num_threads_ <= 1) {
    return;
  }
  stop_ = false;
  epoch_ = 0;
  workers_.reserve(static_cast<size_t>(num_threads_ - 1));
  for (int tid = 1; tid < num_threads_; ++tid) {
    workers_.emplace_back(&PassiveWorkerPool::workerLoop, this, tid);
  }
}

void PassiveWorkerPool::shutdown()
{
  if (workers_.empty()) {
    num_threads_ = 1;
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stop_ = true;
    ++epoch_;
  }
  cv_start_.notify_all();
  for (auto & t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
  workers_.clear();
  num_threads_ = 1;
}

void PassiveWorkerPool::dispatchRows(int total_rows, TaskFn fn, void * ctx)
{
  const int nt = num_threads_;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    total_rows_ = total_rows;
    task_fn_ = fn;
    task_ctx_ = ctx;
    remaining_ = nt - 1;
    ++epoch_;
  }
  cv_start_.notify_all();

  // 主线程直接执行第 0 分片，零额外切换
  const int r0 = 0;
  const int r1 = total_rows / nt;
  if (r0 < r1) {
    fn(ctx, 0, r0, r1);
  }

  std::unique_lock<std::mutex> lk(mtx_);
  cv_done_.wait(lk, [this]() { return remaining_ == 0; });
}

void PassiveWorkerPool::workerLoop(int tid)
{
  uint64_t seen_epoch = 0;
  while (true) {
    TaskFn fn = nullptr;
    void * ctx = nullptr;
    int rows = 0;
    int nt = 1;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_start_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
      if (stop_) {
        return;
      }
      seen_epoch = epoch_;
      fn = task_fn_;
      ctx = task_ctx_;
      rows = total_rows_;
      nt = num_threads_;
    }

    const int r0 = (rows * tid) / nt;
    const int r1 = (rows * (tid + 1)) / nt;
    if (r0 < r1) {
      fn(ctx, tid, r0, r1);
    }

    {
      std::lock_guard<std::mutex> lk(mtx_);
      --remaining_;
      if (remaining_ == 0) {
        cv_done_.notify_one();
      }
    }
  }
}

// ---- ObbBox -------------------------------------------------------------

namespace
{
Eigen::Matrix3f _eulerZyxDeg(float yaw_deg, float pitch_deg, float roll_deg)
{
  const float y = yaw_deg * static_cast<float>(M_PI) / 180.0f;
  const float p = pitch_deg * static_cast<float>(M_PI) / 180.0f;
  const float r = roll_deg * static_cast<float>(M_PI) / 180.0f;
  // ZYX: R = Rz(yaw) * Ry(pitch) * Rx(roll)
  const Eigen::AngleAxisf Rz(y, Eigen::Vector3f::UnitZ());
  const Eigen::AngleAxisf Ry(p, Eigen::Vector3f::UnitY());
  const Eigen::AngleAxisf Rx(r, Eigen::Vector3f::UnitX());
  return (Rz * Ry * Rx).matrix();
}
}  // namespace

ObbBox ObbBox::loadFromJson(const std::string & path)
{
  std::ifstream fs(path);
  if (!fs.is_open()) {
    throw std::runtime_error("ObbBox: cannot open file: " + path);
  }
  nlohmann::json j;
  fs >> j;

  ObbBox box;
  const auto & c = j.at("center");
  const auto & h = j.at("half_extents");
  box.center_ = Eigen::Vector3f(c.at(0).get<float>(), c.at(1).get<float>(), c.at(2).get<float>());
  box.half_ = Eigen::Vector3f(h.at(0).get<float>(), h.at(1).get<float>(), h.at(2).get<float>());
  const float yaw = j.at("yaw_deg").get<float>();
  const float pitch = j.at("pitch_deg").get<float>();
  const float roll = j.at("roll_deg").get<float>();
  const std::string order = j.value("euler_deg_order", std::string("ZYX"));
  if (order != "ZYX") {
    throw std::runtime_error("ObbBox: only ZYX euler order supported, got: " + order);
  }
  const Eigen::Matrix3f R = _eulerZyxDeg(yaw, pitch, roll);
  box.rot_ = R;
  box.rot_t_ = R.transpose();
  box.invert_ = j.value("invert", false);
  return box;
}

// ---- RoiMask ------------------------------------------------------------

RoiMask RoiMask::loadFromFile(const std::string & path)
{
  RoiMask m;
  const cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
  if (raw.empty()) {
    throw std::runtime_error("RoiMask: imread failed: " + path);
  }
  cv::Mat gray;
  if (raw.channels() == 1) {
    gray = raw;
  } else if (raw.channels() == 3) {
    cv::cvtColor(raw, gray, cv::COLOR_BGR2GRAY);
  } else if (raw.channels() == 4) {
    cv::cvtColor(raw, gray, cv::COLOR_BGRA2GRAY);
  } else {
    throw std::runtime_error("RoiMask: unsupported channels: " + std::to_string(raw.channels()));
  }
  if (gray.empty() || !gray.isContinuous()) {
    throw std::runtime_error("RoiMask: invalid buffer");
  }
  m.width_ = static_cast<uint32_t>(gray.cols);
  m.height_ = static_cast<uint32_t>(gray.rows);
  m.data_.assign(gray.data, gray.data + gray.total());
  m.ready_ = true;
  return m;
}

// ---- fusedProject -------------------------------------------------------

void fusedProject(
  const sensor_msgs::msg::Image & depth_msg,
  const CameraIntrinsics & k,
  const RoiMask & roi,
  const sensor_msgs::msg::Image * seg_mask_msg,
  std::vector<Point> & out_points)
{
  out_points.clear();
  const uint32_t W = depth_msg.width;
  const uint32_t H = depth_msg.height;
  if (W == 0 || H == 0 || k.fx == 0.0f || k.fy == 0.0f) return;
  const auto * depth = reinterpret_cast<const float *>(depth_msg.data.data());
  const float inv_fx = 1.0f / k.fx;
  const float inv_fy = 1.0f / k.fy;

  const uint8_t * roi_data = nullptr;
  if (roi.ready() && roi.width() == W && roi.height() == H) {
    roi_data = roi.data();
  }

  const uint8_t * seg_data = nullptr;
  if (seg_mask_msg && seg_mask_msg->width == W && seg_mask_msg->height == H &&
      seg_mask_msg->encoding == "mono8" && seg_mask_msg->step == W)
  {
    seg_data = seg_mask_msg->data.data();
  }

  out_points.reserve(static_cast<size_t>(W) * H / 4);
  for (uint32_t v = 0; v < H; ++v) {
    const size_t row = static_cast<size_t>(v) * W;
    const float y_factor = (static_cast<float>(v) - k.cy) * inv_fy;
    for (uint32_t u = 0; u < W; ++u) {
      const size_t idx = row + u;
      if (roi_data && roi_data[idx] == 0) continue;
      const float z = depth[idx];
      if (!std::isfinite(z) || z <= 0.0f) continue;
      const float x = (static_cast<float>(u) - k.cx) * z * inv_fx;
      const float y = y_factor * z;
      const uint8_t is_tgt = (seg_data && seg_data[idx] > 0) ? 1 : 0;
      out_points.push_back(Point{x, y, z, is_tgt});
    }
  }
}

void fusedProjectTransformAndCrop(
  const sensor_msgs::msg::Image & depth_msg,
  const CameraIntrinsics & k,
  const RoiMask & roi,
  const sensor_msgs::msg::Image * seg_mask_msg,
  const Eigen::Matrix3f & rot,
  const Eigen::Vector3f & trans,
  const ObbBox & obb_box,
  PassiveWorkerPool & pool,
  PipelineBuffers & buffers)
{
  buffers.points.clear();
  const uint32_t W = depth_msg.width;
  const uint32_t H = depth_msg.height;
  if (W == 0 || H == 0 || k.fx == 0.0f || k.fy == 0.0f) return;

  const auto * depth = reinterpret_cast<const float *>(depth_msg.data.data());
  const float inv_fx = 1.0f / k.fx;
  const float inv_fy = 1.0f / k.fy;

  const uint8_t * roi_data = nullptr;
  if (roi.ready() && roi.width() == W && roi.height() == H) {
    roi_data = roi.data();
  }

  const uint8_t * seg_data = nullptr;
  if (seg_mask_msg && seg_mask_msg->width == W && seg_mask_msg->height == H &&
      seg_mask_msg->encoding == "mono8" && seg_mask_msg->step == W)
  {
    seg_data = seg_mask_msg->data.data();
  }

  const int nt = std::max(1, pool.numThreads());
  if (nt == 1) {
    for (uint32_t v = 0; v < H; ++v) {
      const size_t row = static_cast<size_t>(v) * W;
      const float y_factor = (static_cast<float>(v) - k.cy) * inv_fy;
      for (uint32_t u = 0; u < W; ++u) {
        const size_t idx = row + u;
        if (roi_data && roi_data[idx] == 0) continue;
        const float z = depth[idx];
        if (!std::isfinite(z) || z <= 0.0f) continue;
        const float x = (static_cast<float>(u) - k.cx) * z * inv_fx;
        const float y = y_factor * z;
        const Eigen::Vector3f p_world = rot * Eigen::Vector3f(x, y, z) + trans;
        if (!obb_box.contains(p_world)) continue;
        const uint8_t is_tgt = (seg_data && seg_data[idx] > 0) ? 1 : 0;
        buffers.points.push_back(Point{p_world.x(), p_world.y(), p_world.z(), is_tgt});
      }
    }
    return;
  }

  if (buffers.thread_buckets.size() != static_cast<size_t>(nt)) {
    buffers.thread_buckets.resize(static_cast<size_t>(nt));
    const size_t per_bucket_reserve = (static_cast<size_t>(W) * H) / (static_cast<size_t>(nt) * 4) + 256;
    for (auto & bucket : buffers.thread_buckets) {
      bucket.reserve(per_bucket_reserve);
    }
  }

  // 各线程独占写入自有分区桶，无互斥锁、无伪共享
  pool.parallelForRows(static_cast<int>(H), [&](int tid, int v_begin, int v_end) {
    auto & bucket = buffers.thread_buckets[static_cast<size_t>(tid)];
    bucket.clear();
    for (int v = v_begin; v < v_end; ++v) {
      const size_t row = static_cast<size_t>(v) * W;
      const float y_factor = (static_cast<float>(v) - k.cy) * inv_fy;
      for (uint32_t u = 0; u < W; ++u) {
        const size_t idx = row + u;
        if (roi_data && roi_data[idx] == 0) continue;
        const float z = depth[idx];
        if (!std::isfinite(z) || z <= 0.0f) continue;
        const float x = (static_cast<float>(u) - k.cx) * z * inv_fx;
        const float y = y_factor * z;
        const Eigen::Vector3f p_world = rot * Eigen::Vector3f(x, y, z) + trans;
        if (!obb_box.contains(p_world)) continue;
        const uint8_t is_tgt = (seg_data && seg_data[idx] > 0) ? 1 : 0;
        bucket.push_back(Point{p_world.x(), p_world.y(), p_world.z(), is_tgt});
      }
    }
  });

  // 按各桶元素数量计算前缀偏移，无锁连续拷贝汇总
  size_t total_kept = 0;
  for (int t = 0; t < nt; ++t) {
    total_kept += buffers.thread_buckets[static_cast<size_t>(t)].size();
  }
  buffers.points.resize(total_kept);
  size_t offset = 0;
  for (int t = 0; t < nt; ++t) {
    const auto & bucket = buffers.thread_buckets[static_cast<size_t>(t)];
    if (!bucket.empty()) {
      std::memcpy(
        buffers.points.data() + offset,
        bucket.data(),
        bucket.size() * sizeof(Point));
      offset += bucket.size();
    }
  }
}

// ---- VoxelHashGrid ------------------------------------------------------

namespace
{
// 每轴 21 位签名编码，范围 ±1,048,576 体素，5mm 格子下约 ±5km 场景足够
constexpr int32_t kVoxBits = 21;
constexpr int32_t kVoxShift = 1 << (kVoxBits - 1);
constexpr uint64_t kVoxMask = (1ULL << kVoxBits) - 1ULL;
}  // namespace

int64_t VoxelHashGrid::_packKey(int32_t ix, int32_t iy, int32_t iz)
{
  const uint64_t a = static_cast<uint64_t>(ix + kVoxShift) & kVoxMask;
  const uint64_t b = static_cast<uint64_t>(iy + kVoxShift) & kVoxMask;
  const uint64_t c = static_cast<uint64_t>(iz + kVoxShift) & kVoxMask;
  return static_cast<int64_t>(a | (b << kVoxBits) | (c << (2 * kVoxBits)));
}

void VoxelHashGrid::_unpackKey(int64_t key, int32_t & ix, int32_t & iy, int32_t & iz)
{
  const uint64_t u = static_cast<uint64_t>(key);
  ix = static_cast<int32_t>(u & kVoxMask) - kVoxShift;
  iy = static_cast<int32_t>((u >> kVoxBits) & kVoxMask) - kVoxShift;
  iz = static_cast<int32_t>((u >> (2 * kVoxBits)) & kVoxMask) - kVoxShift;
}

void VoxelHashGrid::clear()
{
  grid_.clear();
  target_sizes_.clear();
  other_sizes_.clear();
  adjacency_.clear();
  next_target_cid_ = 0;
  next_other_cid_ = 0;
}

void VoxelHashGrid::buildFromPoints(const std::vector<Point> & points, float leaf_m)
{
  clear();
  leaf_ = leaf_m;
  inv_leaf_ = 1.0f / leaf_m;
  grid_.reserve(points.size() / 4 + 16);

  // 单遍扫入哈希 Single-pass voxel accumulation.
  for (const auto & p : points) {
    const int32_t ix = static_cast<int32_t>(std::floor(p.x * inv_leaf_));
    const int32_t iy = static_cast<int32_t>(std::floor(p.y * inv_leaf_));
    const int32_t iz = static_cast<int32_t>(std::floor(p.z * inv_leaf_));
    const int64_t key = _packKey(ix, iy, iz);
    Voxel & v = grid_[key];
    v.sum_x += p.x;
    v.sum_y += p.y;
    v.sum_z += p.z;
    ++v.count;
    v.target_points += p.is_target;
  }
}

void VoxelHashGrid::rorFilter(int min_neighbors)
{
  if (min_neighbors <= 0) return;

  // 标记要删的 key，避免边遍历边删
  std::vector<int64_t> to_erase;
  to_erase.reserve(grid_.size() / 4);

  for (const auto & kv : grid_) {
    int32_t ix, iy, iz;
    _unpackKey(kv.first, ix, iy, iz);
    int nb = 0;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          if (grid_.count(_packKey(ix + dx, iy + dy, iz + dz))) {
            if (++nb >= min_neighbors) goto done_count;
          }
        }
      }
    }
done_count:
    if (nb < min_neighbors) to_erase.push_back(kv.first);
  }
  for (int64_t k : to_erase) grid_.erase(k);
}

void VoxelHashGrid::_clusterSide(
  bool target_side,
  int32_t & next_cid,
  std::unordered_map<int32_t, uint32_t> & sizes,
  int cluster_min_voxels)
{
  std::vector<int64_t> stack;
  stack.reserve(256);

  for (auto & kv : grid_) {
    Voxel & v0 = kv.second;
    if (v0.cluster_id != -1) continue;
    const bool is_tgt = (v0.target_points > 0);
    if (is_tgt != target_side) continue;

    const int32_t cid = next_cid++;
    v0.cluster_id = cid;
    stack.clear();
    stack.push_back(kv.first);
    uint32_t size = 0;
    while (!stack.empty()) {
      const int64_t k = stack.back();
      stack.pop_back();
      ++size;
      int32_t ix, iy, iz;
      _unpackKey(k, ix, iy, iz);
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const int64_t nk = _packKey(ix + dx, iy + dy, iz + dz);
            auto it = grid_.find(nk);
            if (it == grid_.end()) continue;
            Voxel & nv = it->second;
            if (nv.cluster_id != -1) continue;
            const bool n_is_tgt = (nv.target_points > 0);
            if (n_is_tgt != target_side) continue;
            nv.cluster_id = cid;
            stack.push_back(nk);
          }
        }
      }
    }
    sizes.emplace(cid, size);
  }

  // 过滤过小簇：重置 cluster_id = -2 表示已过滤
  if (cluster_min_voxels > 1) {
    std::unordered_set<int32_t> drop;
    for (const auto & s : sizes) {
      if (s.second < static_cast<uint32_t>(cluster_min_voxels)) drop.insert(s.first);
    }
    for (auto it = sizes.begin(); it != sizes.end(); ) {
      if (drop.count(it->first)) it = sizes.erase(it); else ++it;
    }
    for (auto & kv : grid_) {
      Voxel & v = kv.second;
      if (v.cluster_id >= 0 && (v.target_points > 0) == target_side && drop.count(v.cluster_id)) {
        v.cluster_id = -2;
      }
    }
  }
}

void VoxelHashGrid::clusterAndAdjacency(int cluster_min_voxels)
{
  // 先 target 侧，再 other 侧，cid 空间互不冲突（分别编号）
  _clusterSide(true, next_target_cid_, target_sizes_, cluster_min_voxels);
  _clusterSide(false, next_other_cid_, other_sizes_, cluster_min_voxels);

  // 邻接记录：遍历 other 体素，查 26 邻居命中的 target 簇
  for (auto & kv : grid_) {
    const Voxel & v = kv.second;
    if (v.cluster_id < 0) continue;
    if (v.target_points > 0) continue;
    const int32_t ocid = v.cluster_id;
    int32_t ix, iy, iz;
    _unpackKey(kv.first, ix, iy, iz);
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          auto it = grid_.find(_packKey(ix + dx, iy + dy, iz + dz));
          if (it == grid_.end()) continue;
          const Voxel & nv = it->second;
          if (nv.cluster_id < 0) continue;
          if (nv.target_points == 0) continue;
          adjacency_[nv.cluster_id].insert(ocid);
        }
      }
    }
  }
}

int VoxelHashGrid::selectFinalOtherCluster() const
{
  int best_other = -1;
  uint32_t best_size = 0;
  for (const auto & kv : adjacency_) {
    // 每个 target 下挑最大 other
    int local_best = -1;
    uint32_t local_size = 0;
    for (int32_t ocid : kv.second) {
      auto it = other_sizes_.find(ocid);
      if (it == other_sizes_.end()) continue;
      if (it->second > local_size) {
        local_size = it->second;
        local_best = ocid;
      }
    }
    // 全局选最大
    if (local_size > best_size) {
      best_size = local_size;
      best_other = local_best;
    }
  }
  return best_other;
}

void VoxelHashGrid::extractCluster(
  int other_cid,
  std::vector<Eigen::Vector3f> & xyz_out,
  Eigen::Vector3f & centroid_out) const
{
  xyz_out.clear();
  Eigen::Vector3f sum(0, 0, 0);
  uint32_t total_count = 0;

  for (const auto & kv : grid_) {
    const Voxel & v = kv.second;
    if (v.cluster_id != other_cid) continue;
    if (v.target_points > 0) continue;
    const float c = static_cast<float>(v.count);
    xyz_out.emplace_back(v.sum_x / c, v.sum_y / c, v.sum_z / c);
    sum += Eigen::Vector3f(v.sum_x, v.sum_y, v.sum_z);
    total_count += v.count;
  }
  centroid_out = total_count > 0
    ? Eigen::Vector3f(sum / static_cast<float>(total_count))
    : Eigen::Vector3f::Zero();
}

}  // namespace pc_processor
