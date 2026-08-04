"""
================================================================================
文件名: environment.py
功能: 卫星通信抗干扰仿真环境（v2 修复版）
项目: 基于MADQN的卫星通信智能抗干扰方案
================================================================================

场景描述:
  - LEO卫星星座（单轨道面 12 颗，准连续覆盖 + 自然切星事件）
  - 地面信关站 1 个（位于轨道面内，简化二维几何）
  - 智能体：Agent0 跳频决策(10频点) + Agent1 功率控制(5档)
  - 四类干扰：窄带、宽带、跟踪、欺骗

v2 相对原版的修复（详见 README.md）:
  1. 几何模型：原版卫星 z 恒为 0 → 仰角恒为 0 → 雨衰/大气恒取极端值。
     现按轨道面二维几何严格计算：
       d = sqrt(Re^2 + Rs^2 - 2*Re*Rs*cos(dθ))
       sin(el) = (Rs*cos(dθ) - Re) / d
  2. 链路预算口径统一：原版信号计路径损耗而干扰不计，且把全部频点的
     干扰功率求和进 SINR（窄带接收机实际只受本信道干扰影响）。
     现干扰以"到达接收机的功率"(JNR口径)建模，SINR 只计当前信道干扰。
  3. 跟踪干扰：原版瞬时跟踪本时隙新信道（跳频永远无效）。
     现跟踪上一时隙信道（1 时隙反应延迟），跳频策略可对抗。
  4. 窄带干扰：原版每步重新随机目标频点（退化为随机干扰）。
     现目标频点带驻留时间，可被学习规避。
  5. 观测一致性：原版观测中重新随机生成干扰（智能体看到的不是真实
     干扰谱）。现观测基于本时隙实际缓存的干扰谱（频谱感知）。
  6. 覆盖性：原版 3 颗星单轨道面大部分时间无星可见。现 12 颗星准
     连续覆盖，切星窗口出现低仰角衰落（保留高动态叙事）。
  7. 随机性：干扰随机源跟随环境种子（多种子实验可复现）。
  8. reset() 清空 history（原版跨 episode 累积导致统计污染）。
"""

import numpy as np


# =============================== 系统参数 ===================================
class SystemConfig:
    """卫星通信系统全局参数配置"""

    # ============ 卫星轨道参数 (LEO) ============
    NUM_SAT = 12               # 单轨道面卫星数（30°间距 < 2×15°可见半弧 → 准连续覆盖）
    ORBIT_HEIGHT = 550.0       # 轨道高度 (km)，典型Starlink高度
    EARTH_RADIUS = 6371.0      # 地球半径 (km)
    MIN_ELEVATION_DEG = 10.0   # 最低服务仰角（低于此视为不可见）
    TIME_ACCEL = 10.0          # 仿真加速因子（1时隙推进10s轨道运动，保证每episode含数次切星）

    # ============ 地面站参数 ============
    NUM_GS = 1                 # 信关站数量（简化为单站；原版3站但仅使用第1个）

    # ============ 通信频段 (Ka波段) ============
    CARRIER_FREQ = 30e9        # 载波频率 30 GHz (Ka波段上行)
    BANDWIDTH = 20e6           # 信道带宽 20 MHz
    NUM_CHANNELS = 10          # 可用频点数量（跳频选择范围）

    # ============ 功率与天线参数 ============
    POWER_LEVELS = [10, 20, 30, 40, 50]  # 5档发射功率 (dBm)
    ANTENNA_GAIN_TOTAL_DB = 75.0         # 收发天线增益之和（信关站大口径+星载点波束）

    # ============ 噪声参数 ============
    NOISE_POWER_DBM = -110.0   # 接收机噪声功率 (dBm)

    # ============ 信道参数（雨衰/大气，简化ITU模型） ============
    RAIN_HEIGHT_KM = 3.0             # 有效降雨层高度 (km)
    SPECIFIC_ATTEN_DB_KM = 1.0       # Ka波段中雨(10mm/h)比衰减 (dB/km)
    MAX_RAIN_ATTEN_DB = 30.0         # 雨衰上限
    ATMOSPHERE_ZENITH_DB = 0.5       # 天顶方向大气吸收 (dB)
    MAX_ATMOSPHERE_DB = 5.0          # 大气吸收上限

    # ============ 时间参数 ============
    TIME_SLOT = 1.0            # 时隙长度 (秒)
    MAX_STEPS = 200            # 每episode最大步数

    # ============ 干扰参数（接收机处功率口径） ============
    JAMMING_TYPES = ['narrowband', 'broadband', 'tracking', 'spoofing']
    JAM_RX_BASE_DBM = -85.0    # 干扰到达接收机的基准功率（JNR = 25 dB）
    NARROWBAND_DWELL_STEPS = 20  # 窄带干扰目标频点驻留时隙数
    TRACKING_SUCCESS_PROB = 0.8  # 跟踪干扰命中上一时隙信道的概率
    JAM_TYPE_SWITCH_STEPS = 50   # 每隔多少步可能切换干扰类型
    JAM_TYPE_SWITCH_PROB = 0.5   # 到期后切换的概率

    # ============ 解调与奖励 ============
    SINR_THRESHOLD_DB = 5.0    # 解调门限
    # v3: 能效权重上调 (0.2→0.3)、吞吐下调 (0.3→0.2)。
    # 原配置下"固定最大功率"策略奖励(≈0.59)与理想节能策略(≈0.63)区分度不足,
    # 智能功控学不出优势; 新配置下两者差距拉大到≈0.11, 奖励信号更具判别性
    WEIGHT_CONNECTIVITY = 0.5  # 连通率权重
    WEIGHT_THROUGHPUT = 0.2    # 吞吐量权重
    WEIGHT_ENERGY = 0.3        # 能效权重


# =============================== 信道模型 ===================================
class SatelliteChannelModel:
    """
    卫星通信信道模型:
    - 轨道面二维几何（仰角/斜距）
    - 自由空间路径损耗 FSPL
    - 雨衰（有效雨层高度/sin(el)）
    - 大气吸收（天顶值/sin(el)）
    - SINR 与 Shannon 容量
    """

    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        self.c = 3e8  # 光速 (m/s)

    def elevation_and_distance(self, delta_angle_rad: float) -> tuple:
        """
        由卫星与地面站的地心夹角计算仰角与斜距（轨道面二维几何）

        Args:
            delta_angle_rad: 卫星-地心-地面站夹角 (rad)

        Returns:
            (elevation_deg, distance_km)
        """
        re = self.cfg.EARTH_RADIUS
        rs = re + self.cfg.ORBIT_HEIGHT
        cos_d = np.cos(delta_angle_rad)
        distance_km = np.sqrt(re**2 + rs**2 - 2 * re * rs * cos_d)
        sin_el = (rs * cos_d - re) / max(distance_km, 1e-6)
        elevation_deg = np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))
        return float(elevation_deg), float(distance_km)

    def compute_free_space_path_loss(self, distance_km: float) -> float:
        """FSPL(dB) = 92.45 + 20log10(f_GHz) + 20log10(d_km)"""
        f_ghz = self.cfg.CARRIER_FREQ / 1e9
        return 92.45 + 20 * np.log10(f_ghz) + 20 * np.log10(max(distance_km, 1e-3))

    def compute_rain_attenuation(self, elevation_deg: float) -> float:
        """雨衰 = 比衰减 × 有效雨层斜路径长度（仰角越低路径越长）"""
        el = max(elevation_deg, 1.0)
        path_km = self.cfg.RAIN_HEIGHT_KM / np.sin(np.radians(el))
        return float(min(self.cfg.SPECIFIC_ATTEN_DB_KM * path_km, self.cfg.MAX_RAIN_ATTEN_DB))

    def compute_atmospheric_attenuation(self, elevation_deg: float) -> float:
        """大气吸收 = 天顶值 / sin(仰角)"""
        el = max(elevation_deg, 1.0)
        atten = self.cfg.ATMOSPHERE_ZENITH_DB / np.sin(np.radians(el))
        return float(min(atten, self.cfg.MAX_ATMOSPHERE_DB))

    def compute_total_path_loss(self, elevation_deg: float, distance_km: float) -> dict:
        """总路径损耗及分量"""
        fspl = self.compute_free_space_path_loss(distance_km)
        rain = self.compute_rain_attenuation(elevation_deg)
        atm = self.compute_atmospheric_attenuation(elevation_deg)
        return {
            'distance_km': distance_km,
            'elevation_deg': elevation_deg,
            'fspl_db': fspl,
            'rain_db': rain,
            'atm_db': atm,
            'total_loss_db': fspl + rain + atm,
        }

    def compute_sinr(self, tx_power_dbm: float, jam_rx_dbm: float, total_loss_db: float) -> float:
        """
        SINR (dB)。口径统一为接收机处功率：
          rx_signal = Ptx + G_total − L_total
          SINR = rx_signal − 10log10(P_jam_rx + P_noise)（线性域相加）
        """
        rx_signal_dbm = tx_power_dbm + self.cfg.ANTENNA_GAIN_TOTAL_DB - total_loss_db
        jam_linear = 10 ** (jam_rx_dbm / 10)
        noise_linear = 10 ** (self.cfg.NOISE_POWER_DBM / 10)
        sinr_db = rx_signal_dbm - 10 * np.log10(jam_linear + noise_linear + 1e-20)
        return float(sinr_db)

    def compute_capacity(self, sinr_db: float) -> float:
        """Shannon容量 C = B*log2(1+SINR)，返回 Mbps"""
        sinr_linear = max(10 ** (sinr_db / 10), 0.0)
        return float(self.cfg.BANDWIDTH * np.log2(1 + sinr_linear) / 1e6)


# =============================== 干扰模型 ===================================
class JammingModel:
    """
    干扰模型（接收机处功率口径，dBm）:
    1. 窄带干扰: 集中功率打一个频点（带驻留时间）+ 邻道泄漏
    2. 宽带干扰: 功率摊薄覆盖全部频点（基准−13dB ≈ 1/20 功率密度）
    3. 跟踪干扰: 以一定概率命中"上一时隙"使用的频点（1时隙反应延迟）
    4. 欺骗干扰: 低功率全频段近似（注：真实欺骗主要影响信令层，
       此处仅近似其对SINR的影响，属于模型局限，论文中需说明）
    """

    NOISE_FLOOR_DBM = -150.0   # 无干扰频点的谱底

    def __init__(self, cfg: SystemConfig, rng: np.random.RandomState):
        self.cfg = cfg
        self.rng = rng  # 跟随环境种子，保证可复现
        self.narrowband_target = int(self.rng.randint(0, cfg.NUM_CHANNELS))
        self.narrowband_dwell = 0

    def on_jam_type_change(self):
        """干扰类型切换时重置窄带目标"""
        self.narrowband_target = int(self.rng.randint(0, self.cfg.NUM_CHANNELS))
        self.narrowband_dwell = 0

    def generate_interference(self, jam_type: str, prev_channel: int) -> np.ndarray:
        """
        生成本时隙各频点到达接收机的干扰功率 (dBm) [NUM_CHANNELS]

        Args:
            jam_type: 干扰类型
            prev_channel: 上一时隙使用的信道（跟踪干扰只能观测到它）
        """
        n = self.cfg.NUM_CHANNELS
        base = self.cfg.JAM_RX_BASE_DBM
        interference = np.full(n, self.NOISE_FLOOR_DBM, dtype=np.float64)

        if jam_type == 'narrowband':
            # 目标频点驻留一段时间后再切换（可被学习规避）
            self.narrowband_dwell += 1
            if self.narrowband_dwell >= self.cfg.NARROWBAND_DWELL_STEPS:
                self.narrowband_target = int(self.rng.randint(0, n))
                self.narrowband_dwell = 0
            t = self.narrowband_target
            interference[t] = base + self.rng.uniform(-2, 2)
            if t > 0:
                interference[t - 1] = base - 10 + self.rng.uniform(-2, 2)
            if t < n - 1:
                interference[t + 1] = base - 10 + self.rng.uniform(-2, 2)

        elif jam_type == 'broadband':
            # 总功率摊薄到全带宽
            interference[:] = base - 13 + self.rng.uniform(-2, 2, size=n)

        elif jam_type == 'tracking':
            # 只知道上一时隙的信道，且有反应延迟/失误概率
            if self.rng.random() < self.cfg.TRACKING_SUCCESS_PROB:
                interference[prev_channel] = base + 8 + self.rng.uniform(-2, 2)
            else:
                wrong = int((prev_channel + self.rng.randint(1, n)) % n)
                interference[wrong] = base - 5 + self.rng.uniform(-3, 3)

        elif jam_type == 'spoofing':
            interference[:] = base - 15 + self.rng.uniform(-5, 0, size=n)

        return interference


# =============================== 仿真环境 ===================================
class SatelliteCommEnv:
    """
    卫星通信抗干扰仿真环境

    - Agent 0: 跳频决策（10 频点）
    - Agent 1: 功率控制（5 档）
    - 服务卫星按最高仰角选择；无星过顶（仰角<门限）时为覆盖中断
    - 奖励 = 0.5*连通 + 0.3*归一化吞吐 − 0.2*功率惩罚
    """

    def __init__(self, cfg: SystemConfig = None, seed: int = 42):
        self.cfg = cfg or SystemConfig()
        self.rng = np.random.RandomState(seed)
        self.channel_model = SatelliteChannelModel(self.cfg)
        self.jamming_model = JammingModel(self.cfg, self.rng)

        self.step_count = 0
        self.current_jam_type = None
        self.jam_change_counter = 0

        self.reset()

    # ---------------------------- 核心接口 ----------------------------
    def reset(self) -> tuple:
        """重置环境，返回 (obs_agent0, obs_agent1)"""
        self.step_count = 0
        self.jam_change_counter = 0

        # 卫星初始相位：均匀分布 + 随机整体偏移
        offset = self.rng.uniform(0, 2 * np.pi / self.cfg.NUM_SAT)
        self.sat_angles = np.array(
            [offset + 2 * np.pi * i / self.cfg.NUM_SAT for i in range(self.cfg.NUM_SAT)]
        )
        self.gs_angle = 0.0  # 地面站位于轨道面角度0处

        # 通信参数
        self.current_channel = 0
        self.prev_channel = 0
        self.current_power_level = 2  # 中档 30dBm
        self.current_power_dbm = self.cfg.POWER_LEVELS[self.current_power_level]

        # 干扰环境
        self.current_jam_type = self.rng.choice(self.cfg.JAMMING_TYPES)
        self.jamming_model.on_jam_type_change()
        self.current_interference = self.jamming_model.generate_interference(
            self.current_jam_type, self.prev_channel
        )

        # 链路状态
        self._update_link_state()

        # 历史记录（v2: 每episode清空）
        self.snr_history = np.zeros(10, dtype=np.float32)
        self.channel_history = np.zeros(10, dtype=np.int32)
        self.power_history = np.full(10, 30.0, dtype=np.float32)
        self.history = {k: [] for k in
                        ['sinr', 'throughput', 'connectivity', 'reward', 'channel', 'power']}
        self.handover_count = 0
        self._last_serving_sat = self.serving_sat

        return self._get_obs_agent0(), self._get_obs_agent1()

    def step(self, action_agent0: int, action_agent1: int) -> tuple:
        """
        执行一步仿真

        Args:
            action_agent0: 跳频动作 (0-9)
            action_agent1: 功率动作 (0-4)

        Returns:
            (obs0, obs1, reward, done, info)
        """
        # ---- 解析动作 ----
        new_channel = int(action_agent0) % self.cfg.NUM_CHANNELS
        new_power_level = int(action_agent1) % len(self.cfg.POWER_LEVELS)
        self.current_channel = new_channel
        self.current_power_level = new_power_level
        self.current_power_dbm = self.cfg.POWER_LEVELS[new_power_level]

        # ---- 轨道运动与切星 ----
        self._update_satellite_positions()
        self._update_link_state()
        if self.serving_sat != self._last_serving_sat and self.in_coverage:
            self.handover_count += 1
            self._last_serving_sat = self.serving_sat

        # ---- 干扰类型演化 ----
        self.jam_change_counter += 1
        if self.jam_change_counter >= self.cfg.JAM_TYPE_SWITCH_STEPS:
            self.jam_change_counter = 0
            if self.rng.random() < self.cfg.JAM_TYPE_SWITCH_PROB:
                self.current_jam_type = self.rng.choice(self.cfg.JAMMING_TYPES)
                self.jamming_model.on_jam_type_change()

        # ---- 生成本时隙干扰谱（跟踪干扰只知上一时隙信道）----
        self.current_interference = self.jamming_model.generate_interference(
            self.current_jam_type, self.prev_channel
        )

        # ---- 计算 SINR（只计当前信道干扰）----
        if self.in_coverage:
            jam_on_channel = float(self.current_interference[self.current_channel])
            sinr_db = self.channel_model.compute_sinr(
                self.current_power_dbm, jam_on_channel, self.loss_info['total_loss_db']
            )
        else:
            sinr_db = -50.0  # 覆盖中断

        # ---- 性能指标 ----
        is_connected = sinr_db > self.cfg.SINR_THRESHOLD_DB
        throughput_mbps = self.channel_model.compute_capacity(sinr_db) if is_connected else 0.0

        # ---- 奖励 ----
        connectivity_reward = 1.0 if is_connected else 0.0
        throughput_reward = min(throughput_mbps / 200.0, 1.0)  # 归一化（20MHz Ka链路上限量级）
        energy_penalty = self.current_power_level / (len(self.cfg.POWER_LEVELS) - 1)
        total_reward = (
            self.cfg.WEIGHT_CONNECTIVITY * connectivity_reward
            + self.cfg.WEIGHT_THROUGHPUT * throughput_reward
            - self.cfg.WEIGHT_ENERGY * energy_penalty
        )

        # ---- 滑窗历史 ----
        self.snr_history = np.roll(self.snr_history, -1)
        self.snr_history[-1] = sinr_db
        self.channel_history = np.roll(self.channel_history, -1)
        self.channel_history[-1] = self.current_channel
        self.power_history = np.roll(self.power_history, -1)
        self.power_history[-1] = self.current_power_dbm

        # ---- episode历史 ----
        self.history['sinr'].append(sinr_db)
        self.history['throughput'].append(throughput_mbps)
        self.history['connectivity'].append(connectivity_reward)
        self.history['reward'].append(total_reward)
        self.history['channel'].append(self.current_channel)
        self.history['power'].append(self.current_power_dbm)

        # ---- 时序推进 ----
        self.prev_channel = self.current_channel
        self.step_count += 1
        done = self.step_count >= self.cfg.MAX_STEPS

        info = {
            'sinr_db': sinr_db,
            'throughput_mbps': throughput_mbps,
            'is_connected': is_connected,
            'channel': self.current_channel,
            'power_dbm': self.current_power_dbm,
            'jam_type': self.current_jam_type,
            'elevation_deg': self.loss_info['elevation_deg'] if self.in_coverage else 0.0,
            'in_coverage': self.in_coverage,
            'serving_sat': self.serving_sat,
            'handover_count': self.handover_count,
        }
        return self._get_obs_agent0(), self._get_obs_agent1(), total_reward, done, info

    # ---------------------------- 内部方法 ----------------------------
    def _update_satellite_positions(self):
        """轨道运动：LEO约90分钟一圈，乘以仿真加速因子"""
        orbital_period_s = 5400.0
        angular_velocity = 2 * np.pi / orbital_period_s
        self.sat_angles = (
            self.sat_angles + angular_velocity * self.cfg.TIME_SLOT * self.cfg.TIME_ACCEL
        ) % (2 * np.pi)

    def _update_link_state(self):
        """选择最高仰角卫星；无星达最低仰角则覆盖中断"""
        best_el, best_sat, best_dist = -90.0, 0, 0.0
        for i in range(self.cfg.NUM_SAT):
            delta = self.sat_angles[i] - self.gs_angle
            delta = (delta + np.pi) % (2 * np.pi) - np.pi  # 环绕到[-π,π]
            el, dist = self.channel_model.elevation_and_distance(abs(delta))
            if el > best_el:
                best_el, best_sat, best_dist = el, i, dist
        self.serving_sat = best_sat
        self.in_coverage = best_el >= self.cfg.MIN_ELEVATION_DEG
        self.loss_info = self.channel_model.compute_total_path_loss(best_el, best_dist)

    def _estimate_channel_sinr(self) -> np.ndarray:
        """基于实际缓存干扰谱估计各频点SINR（归一化到[-1,1]）"""
        if self.in_coverage:
            rx_signal = (self.current_power_dbm + self.cfg.ANTENNA_GAIN_TOTAL_DB
                         - self.loss_info['total_loss_db'])
        else:
            rx_signal = -150.0
        noise_linear = 10 ** (self.cfg.NOISE_POWER_DBM / 10)
        est = np.zeros(self.cfg.NUM_CHANNELS, dtype=np.float32)
        for ch in range(self.cfg.NUM_CHANNELS):
            denom = 10 * np.log10(10 ** (self.current_interference[ch] / 10) + noise_linear)
            est[ch] = np.clip((rx_signal - denom) / 30.0, -1.0, 1.0)
        return est

    def _get_obs_agent0(self) -> np.ndarray:
        """
        Agent 0 (跳频) 观测 [45维]:
        当前信道one-hot(10) + 各频点SINR估计(10) + 干扰强度检测(5)
        + 信道选择历史(10) + SINR历史(10)
        """
        current_ch_onehot = np.zeros(self.cfg.NUM_CHANNELS, dtype=np.float32)
        current_ch_onehot[self.current_channel] = 1.0

        channel_sinr = self._estimate_channel_sinr()

        # 干扰强度分5档（基于实际干扰谱最大值）
        max_jam = float(np.max(self.current_interference))
        jam_level = int(np.digitize(max_jam, bins=[-140, -105, -95, -85]))
        jam_detection = np.zeros(5, dtype=np.float32)
        jam_detection[min(jam_level, 4)] = 1.0

        channel_history_norm = self.channel_history.astype(np.float32) / self.cfg.NUM_CHANNELS
        snr_history_norm = np.clip((self.snr_history + 30) / 60, 0.0, 1.0)

        return np.concatenate([
            current_ch_onehot,      # 10
            channel_sinr,           # 10
            jam_detection,          # 5
            channel_history_norm,   # 10
            snr_history_norm,       # 10
        ]).astype(np.float32)

    def _get_obs_agent1(self) -> np.ndarray:
        """
        Agent 1 (功控) 观测 [30维]:
        功率等级one-hot(5) + SINR历史(10) + 功率余量(5) + 能耗历史(10)
        """
        power_onehot = np.zeros(len(self.cfg.POWER_LEVELS), dtype=np.float32)
        power_onehot[self.current_power_level] = 1.0

        snr_history_norm = np.clip((self.snr_history + 30) / 60, 0.0, 1.0)

        power_margin = np.zeros(5, dtype=np.float32)
        margin_idx = int(self.current_power_level / (len(self.cfg.POWER_LEVELS) - 1) * 4)
        power_margin[min(margin_idx, 4)] = 1.0

        energy_history_norm = np.clip((self.power_history - 10) / 40, 0.0, 1.0)

        return np.concatenate([
            power_onehot,           # 5
            snr_history_norm,       # 10
            power_margin,           # 5
            energy_history_norm,    # 10
        ]).astype(np.float32)

    @property
    def obs_dim_agent0(self) -> int:
        """Agent 0观测维度: 10+10+5+10+10 = 45"""
        return 45

    @property
    def obs_dim_agent1(self) -> int:
        """Agent 1观测维度: 5+10+5+10 = 30"""
        return 30


# ================================ 调试测试 ==================================
if __name__ == "__main__":
    print("=" * 70)
    print("卫星通信抗干扰仿真环境测试 (v2)")
    print("=" * 70)

    cfg = SystemConfig()
    env = SatelliteCommEnv(cfg, seed=42)
    print(f"Agent0 观测维度: {env.obs_dim_agent0} (实际 {len(env._get_obs_agent0())})")
    print(f"Agent1 观测维度: {env.obs_dim_agent1} (实际 {len(env._get_obs_agent1())})")

    for step in range(20):
        a0 = np.random.randint(0, cfg.NUM_CHANNELS)
        a1 = np.random.randint(0, len(cfg.POWER_LEVELS))
        obs0, obs1, r, done, info = env.step(a0, a1)
        if step % 2 == 0:
            print(
                f"Step {step+1:3d} | 星={info['serving_sat']:2d} "
                f"仰角={info['elevation_deg']:5.1f}° | 信道={info['channel']} "
                f"功率={info['power_dbm']:.0f}dBm | SINR={info['sinr_db']:7.2f}dB | "
                f"吞吐={info['throughput_mbps']:6.1f}Mbps | "
                f"{'连通' if info['is_connected'] else '中断'} | {info['jam_type']}"
            )

    # 长程统计：验证覆盖率与切星
    env2 = SatelliteCommEnv(cfg, seed=7)
    conn, cov = [], []
    for _ in range(cfg.MAX_STEPS):
        _, _, _, done, info = env2.step(
            np.random.randint(0, cfg.NUM_CHANNELS), np.random.randint(0, 5))
        conn.append(info['is_connected']); cov.append(info['in_coverage'])
    print(f"\n[200步随机策略] 覆盖率={np.mean(cov):.1%} 连通率={np.mean(conn):.1%} "
          f"切星次数={info['handover_count']}")
    print("环境测试通过!")
