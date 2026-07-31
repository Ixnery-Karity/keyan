"""
================================================================================
文件名: environment.py
功能: 卫星通信抗干扰仿真环境
项目: 基于MADQN的卫星通信智能抗干扰方案
================================================================================

场景描述:
  - LEO卫星星座（3颗卫星作为空中接入点）
  - 地面信关站（3个地面站）
  - 智能体：跳频决策 + 功率控制
  - 四类干扰：窄带、宽带、跟踪、欺骗

卫星通信特点:
  - Ka波段 (30 GHz) 上行链路
  - LEO轨道高度 500-2000 km
  - 雨衰、大气吸收等信道损耗
  - 动态拓扑（卫星高速运动）
"""

import numpy as np


# =============================== 系统参数 ===================================
class SystemConfig:
    """卫星通信系统全局参数配置"""

    # ============ 卫星轨道参数 (LEO) ============
    NUM_SAT = 3                # 卫星数量
    ORBIT_HEIGHT = 550.0       # 轨道高度 (km)，典型Starlink高度
    EARTH_RADIUS = 6371.0      # 地球半径 (km)

    # ============ 地面站参数 ============
    NUM_GS = 3                 # 地面信关站数量

    # ============ 通信频段 (Ka波段) ============
    CARRIER_FREQ = 30e9        # 载波频率 30 GHz (Ka波段)
    BANDWIDTH = 20e6          # 信道带宽 20 MHz
    NUM_CHANNELS = 10          # 可用频点数量（跳频选择范围）

    # ============ 功率参数 ============
    MAX_POWER_DBM = 50.0       # 最大发射功率 dBm (100 W)
    MIN_POWER_DBM = 10.0       # 最小发射功率 dBm (10 mW)
    POWER_LEVELS = [10, 20, 30, 40, 50]  # 5档功率等级 (dBm)

    # ============ 噪声参数 ============
    NOISE_POWER_DBM = -110.0   # 噪声功率 dBm (参考灵敏度)
    NOISE_FIGURE_DB = 3.0     # 接收机噪声系数 dB

    # ============ 信道参数 ============
    # 雨衰参数 (ITU-R P.838)
    RAIN_RATE_MM_H = 10.0      # 降雨率 mm/h (中等雨量)
    SPECIFIC_ATTENUATION = 5.0 # 雨衰比衰减 dB/km
    CLOUD_ATTENUATION_DB = 3.0 # 云层附加衰减 dB

    # 大气吸收 (氧分子、水蒸气)
    ATMOSPHERE_ATTEN_DB = 0.5  # 大气吸收衰减 dB

    # ============ 时间参数 ============
    TIME_SLOT = 1.0           # 时隙长度 (秒)
    MAX_STEPS = 200            # 每episode最大步数

    # ============ 干扰参数 ============
    JAMMING_TYPES = ['narrowband', 'broadband', 'tracking', 'spoofing']
    JAM_POWER_DBM = 30.0       # 干扰机功率 dBm

    # ============ 奖励权重 ============
    WEIGHT_CONNECTIVITY = 0.5  # 连通率权重
    WEIGHT_THROUGHPUT = 0.3    # 吞吐量权重
    WEIGHT_ENERGY = 0.2        # 能效权重


# =============================== 信道模型 ===================================
class SatelliteChannelModel:
    """
    卫星通信信道模型

    包含:
    - 自由空间路径损耗 (FSPL)
    - 雨衰 (Rain Attenuation)
    - 大气吸收 (Atmospheric Absorption)
    - 电离层闪烁 (Ionospheric Scintillation)
    - 多普勒频移 (Doppler Shift)
    """

    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        # 光速 (m/s)
        self.c = 3e8

    def compute_free_space_path_loss(self, distance_km: float) -> float:
        """
        计算自由空间路径损耗 (dB)

        FSPL(dB) = 20log10(4πd/λ) = 20log10(d) + 20log10(f) + 92.45

        Args:
            distance_km: 传播距离 (km)

        Returns:
            fspl_db: 自由空间路径损耗 (dB)
        """
        # 公式: FSPL = 20*log10(4*pi*d/lambda)
        # 其中 d = distance_km * 1000 (转为米)
        # lambda = c / f
        d_m = distance_km * 1000
        wavelength_m = self.c / self.cfg.CARRIER_FREQ
        fspl_db = 20 * np.log10(4 * np.pi * d_m / wavelength_m)
        return fspl_db

    def compute_rain_attenuation(self, elevation_deg: float) -> float:
        """
        计算雨衰 (dB)

        基于ITU-R P.838建议书，雨衰与仰角和降雨率相关

        Args:
            elevation_deg: 卫星仰角 (degrees)

        Returns:
            rain_atten_db: 雨衰 (dB)
        """
        # 有效路径长度因子
        # 对于Ka波段，中等降雨率(10mm/h)，仰角30-60度
        if elevation_deg <= 0:
            return 50.0  # 极端情况

        # 简化雨衰模型 (与仰角成反比，与降雨率成正比)
        path_length_km = self.cfg.ORBIT_HEIGHT / np.sin(np.radians(elevation_deg))
        rain_atten_db = self.cfg.SPECIFIC_ATTENUATION * path_length_km / 1000  # 归一化

        # 仰角越低，路径越长，衰减越大
        elevation_factor = 1.0 / np.sin(np.radians(max(elevation_deg, 5)))
        rain_atten_db *= elevation_factor

        # Ka波段雨衰可达20dB/km，这里做简化处理
        return min(rain_atten_db, 30.0)  # 限制最大30dB

    def compute_atmospheric_attenuation(self, elevation_deg: float) -> float:
        """
        计算大气吸收衰减 (dB)

        Ka波段主要受氧分子和水蒸气吸收影响
        """
        if elevation_deg <= 0:
            return 20.0

        # 大气吸收与路径长度相关
        path_factor = 1.0 / np.sin(np.radians(max(elevation_deg, 5)))
        atten_db = self.cfg.ATMOSPHERE_ATTEN_DB * path_factor

        return min(atten_db, 5.0)

    def compute_total_path_loss(self, sat_pos: np.ndarray, gs_pos: np.ndarray) -> dict:
        """
        计算总路径损耗及分解

        Args:
            sat_pos: 卫星位置 [x, y, z] km (地心坐标系)
            gs_pos: 地面站位置 [x, y] km (地表坐标)

        Returns:
            loss_info: 包含各分量和总损耗的字典
        """
        # 计算距离
        # 简化：假设地面站在地心坐标系原点附近
        dx = sat_pos[0] - gs_pos[0]
        dy = sat_pos[1] - gs_pos[1]
        dz = sat_pos[2]
        distance_km = np.sqrt(dx**2 + dy**2 + dz**2)

        # 计算仰角
        # 简化：asin((R+h)/d * sin(arcsin(d/R) - ...))
        # 这里用简化公式
        elevation_rad = np.arcsin(dz / distance_km)
        elevation_deg = np.degrees(elevation_rad)

        # 自由空间路径损耗
        fspl = self.compute_free_space_path_loss(distance_km)

        # 雨衰
        rain = self.compute_rain_attenuation(elevation_deg)

        # 大气吸收
        atm = self.compute_atmospheric_attenuation(elevation_deg)

        # 总损耗
        total_loss = fspl + rain + atm

        return {
            'distance_km': distance_km,
            'elevation_deg': elevation_deg,
            'fspl_db': fspl,
            'rain_db': rain,
            'atm_db': atm,
            'total_loss_db': total_loss,
        }

    def compute_sinr(
        self,
        signal_power_dbm: float,
        interference_power_dbm: float,
        total_loss_db: float,
    ) -> float:
        """
        计算SINR (dB)

        Args:
            signal_power_dbm: 信号发射功率 (dBm)
            interference_power_dbm: 干扰功率 (dBm)
            total_loss_db: 总路径损耗 (dB)

        Returns:
            sinr_db: 信干噪比 (dB)
        """
        # 接收信号功率 = 发射功率 - 路径损耗
        rx_signal_dbm = signal_power_dbm - total_loss_db

        # 干扰功率（已经考虑了传播损耗）
        interference_dbm = interference_power_dbm

        # 噪声功率
        noise_dbm = self.cfg.NOISE_POWER_DBM

        # SINR计算
        signal_linear = 10 ** (rx_signal_dbm / 10)
        interference_linear = 10 ** (interference_dbm / 10)
        noise_linear = 10 ** (noise_dbm / 10)

        sinr_linear = signal_linear / (interference_linear + noise_linear + 1e-12)
        sinr_db = 10 * np.log10(sinr_linear + 1e-12)

        return sinr_db

    def compute_capacity(self, sinr_db: float) -> float:
        """
        Shannon信道容量 (Mbps)

        C = B * log2(1 + SINR)
        """
        sinr_linear = max(10 ** (sinr_db / 10), 1e-6)
        capacity_bps = self.cfg.BANDWIDTH * np.log2(1 + sinr_linear)
        return capacity_bps / 1e6  # Mbps


# =============================== 干扰模型 ===================================
class JammingModel:
    """
    干扰模型

    四类干扰:
    1. 窄带干扰 (Narrowband): 针对特定频点
    2. 宽带干扰 (Broadband): 覆盖整个跳频带宽
    3. 跟踪干扰 (Tracking): 跟随当前使用的频点
    4. 欺骗干扰 (Spoofing): 注入虚假信号
    """

    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        self.rng = np.random.RandomState(42)

    def generate_interference(
        self,
        jam_type: str,
        current_channel: int,
        power_level: int,
    ) -> np.ndarray:
        """
        生成干扰功率谱

        Args:
            jam_type: 干扰类型
            current_channel: 当前使用的信道索引
            power_level: 当前功率等级 (0-4)

        Returns:
            interference_dbm: 每个频点的干扰功率 (dBm) [NUM_CHANNELS]
        """
        num_channels = self.cfg.NUM_CHANNELS
        base_power = self.cfg.JAM_POWER_DBM

        # 初始化为噪声底
        interference = np.full(num_channels, -150.0)  # 无干扰时为噪声水平

        if jam_type == 'narrowband':
            # 窄带干扰：只干扰一个或几个相邻频点
            target_ch = self.rng.randint(0, num_channels)
            interference[target_ch] = base_power + self.rng.uniform(-5, 5)
            # 可能干扰相邻频点
            if target_ch > 0:
                interference[target_ch - 1] = base_power - 10 + self.rng.uniform(-3, 3)
            if target_ch < num_channels - 1:
                interference[target_ch + 1] = base_power - 10 + self.rng.uniform(-3, 3)

        elif jam_type == 'broadband':
            # 宽带干扰：所有频点都有干扰
            interference[:] = base_power - 20 + self.rng.uniform(-5, 5)

        elif jam_type == 'tracking':
            # 跟踪干扰：跟随当前使用的信道
            interference[current_channel] = base_power + 5 + self.rng.uniform(-3, 3)
            # 跟踪干扰器有一定的反应延迟，所以有一定概率跟踪错误
            if self.rng.random() < 0.2:
                # 20%概率跟踪错误（上一步的信道）
                wrong_ch = (current_channel + self.rng.randint(1, num_channels)) % num_channels
                interference[wrong_ch] = base_power - 5 + self.rng.uniform(-5, 5)

        elif jam_type == 'spoofing':
            # 欺骗干扰：所有频点都有低功率干扰（模拟合法信号）
            interference[:] = base_power - 15 + self.rng.uniform(-10, 0)

        else:
            # 无干扰
            pass

        return interference

    def get_total_interference_power(self, interference_dbm: np.ndarray) -> float:
        """
        计算总干扰功率

        Returns:
            total_interference_dbm: 总干扰功率 (dBm)
        """
        # 线性叠加干扰功率
        interference_linear = np.sum(10 ** (interference_dbm / 10))
        total_interference_dbm = 10 * np.log10(interference_linear + 1e-12)
        return total_interference_dbm


# =============================== 仿真环境 ===================================
class SatelliteCommEnv:
    """
    卫星通信抗干扰仿真环境

    描述:
    - LEO卫星星座（3颗）作为空中接入点
    - 地面信关站（3个）作为通信终端
    - 智能体控制跳频选择和功率分配
    - 四类干扰环境

    智能体:
    - Agent 0: 跳频决策（选择最优频点）
    - Agent 1: 功率控制（选择功率等级）

    奖励:
    - 连通率：SINR > 门限的时间比例
    - 吞吐量：有效数据速率
    - 能效：吞吐量/功率消耗
    """

    def __init__(self, cfg: SystemConfig = None, seed: int = 42):
        self.cfg = cfg or SystemConfig()
        self.channel_model = SatelliteChannelModel(self.cfg)
        self.jamming_model = JammingModel(self.cfg)
        self.rng = np.random.RandomState(seed)

        self.step_count = 0
        self.current_jam_type = None
        self.jam_change_counter = 0

        self.history = {
            'sinr': [],
            'throughput': [],
            'connectivity': [],
            'reward': [],
            'channel': [],
            'power': [],
        }

        self.reset()

    def reset(self) -> tuple:
        """重置环境，返回 (obs_agent0, obs_agent1)"""
        self.step_count = 0

        # ============ 初始化卫星位置 ============
        # 简化的LEO轨道模型：卫星在固定轨道上匀速运动
        # 使用轨道角表示位置
        self.sat_angles = np.array([0, 2*np.pi/3, 4*np.pi/3])  # 均匀分布
        self.sat_orbit_radius = self.cfg.EARTH_RADIUS + self.cfg.ORBIT_HEIGHT  # km

        # 计算卫星位置 (简化：假设在xy平面轨道上)
        self.sat_positions = np.zeros((self.cfg.NUM_SAT, 3), dtype=np.float32)
        for i, angle in enumerate(self.sat_angles):
            self.sat_positions[i] = [
                self.sat_orbit_radius * np.cos(angle),
                self.sat_orbit_radius * np.sin(angle),
                0  # z坐标简化处理
            ]

        # ============ 初始化地面站位置 ============
        # 地面站分布在地球表面（简化为平面分布）
        gs_angles = np.array([np.pi/6, np.pi/2, 5*np.pi/6])
        gs_radius = self.cfg.EARTH_RADIUS  # 地球半径
        self.gs_positions = np.zeros((self.cfg.NUM_GS, 2), dtype=np.float32)
        for i, angle in enumerate(gs_angles):
            self.gs_positions[i] = [
                gs_radius * np.cos(angle) - gs_radius * 0.8,
                gs_radius * np.sin(angle)
            ]

        # ============ 初始化通信参数 ============
        self.current_channel = 0  # 当前使用的信道
        self.current_power_level = 4  # 当前功率等级（中等）
        self.current_power_dbm = self.cfg.POWER_LEVELS[self.current_power_level]

        # ============ 初始化干扰环境 ============
        self._set_new_jamming()

        # ============ 初始化历史记录 ============
        self.snr_history = np.zeros(10, dtype=np.float32)  # SINR历史
        self.channel_history = np.zeros(10, dtype=np.int32)  # 信道选择历史
        self.power_history = np.zeros(10, dtype=np.float32)  # 功率历史

        return self._get_obs_agent0(), self._get_obs_agent1()

    def _set_new_jamming(self):
        """设置新的干扰模式"""
        # 按一定概率切换干扰类型
        if self.rng.random() < 0.1:  # 10%概率切换
            self.current_jam_type = self.rng.choice(self.cfg.JAMMING_TYPES)
        else:
            if self.current_jam_type is None:
                self.current_jam_type = self.rng.choice(self.cfg.JAMMING_TYPES)

    def _update_satellite_positions(self):
        """更新卫星位置（模拟轨道运动）"""
        # 角速度：LEO卫星约90分钟一圈
        # 每个时隙(1秒)移动的角度
        orbital_period_s = 5400  # 90分钟 = 5400秒
        angular_velocity = 2 * np.pi / orbital_period_s

        for i in range(self.cfg.NUM_SAT):
            self.sat_angles[i] += angular_velocity * self.cfg.TIME_SLOT
            self.sat_angles[i] %= (2 * np.pi)

            # 更新位置
            self.sat_positions[i, 0] = self.sat_orbit_radius * np.cos(self.sat_angles[i])
            self.sat_positions[i, 1] = self.sat_orbit_radius * np.sin(self.sat_angles[i])

    def step(self, action_agent0: int, action_agent1: int) -> tuple:
        """
        执行一步仿真

        Args:
            action_agent0: 跳频动作 (0-9，选择信道索引)
            action_agent1: 功率控制动作 (0-4，选择功率等级索引)

        Returns:
            (obs0, obs1, reward, done, info)
        """
        # ---- 解析动作 ----
        new_channel = int(action_agent0) % self.cfg.NUM_CHANNELS
        new_power_level = int(action_agent1) % len(self.cfg.POWER_LEVELS)
        new_power_dbm = self.cfg.POWER_LEVELS[new_power_level]

        # ---- 更新通信参数 ----
        self.current_channel = new_channel
        self.current_power_level = new_power_level
        self.current_power_dbm = new_power_dbm

        # ---- 更新卫星位置 ----
        self._update_satellite_positions()

        # ---- 动态更新干扰 ----
        self.jam_change_counter += 1
        if self.jam_change_counter >= 50:  # 每50步可能切换干扰类型
            self._set_new_jamming()
            self.jam_change_counter = 0

        # ---- 生成干扰 ----
        interference_dbm = self.jamming_model.generate_interference(
            self.current_jam_type,
            self.current_channel,
            self.current_power_level,
        )
        total_interference_dbm = self.jamming_model.get_total_interference_power(interference_dbm)

        # ---- 计算信道质量 ----
        # 选择服务卫星（最近的）
        serving_sat = 0
        min_dist = float('inf')
        for sat_idx in range(self.cfg.NUM_SAT):
            dx = self.sat_positions[sat_idx, 0] - self.gs_positions[0, 0]
            dy = self.sat_positions[sat_idx, 1] - self.gs_positions[0, 1]
            dz = self.sat_positions[sat_idx, 2]
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            if dist < min_dist:
                min_dist = dist
                serving_sat = sat_idx

        # 计算路径损耗
        sat_pos = self.sat_positions[serving_sat]
        gs_pos = self.gs_positions[0]  # 假设第一个地面站
        loss_info = self.channel_model.compute_total_path_loss(sat_pos, gs_pos)

        # 计算SINR
        sinr_db = self.channel_model.compute_sinr(
            self.current_power_dbm,
            total_interference_dbm,
            loss_info['total_loss_db'],
        )

        # 更新历史
        self.snr_history = np.roll(self.snr_history, -1)
        self.snr_history[-1] = sinr_db
        self.channel_history = np.roll(self.channel_history, -1)
        self.channel_history[-1] = self.current_channel
        self.power_history = np.roll(self.power_history, -1)
        self.power_history[-1] = self.current_power_dbm

        # ---- 计算性能指标 ----
        sinr_threshold_db = 5.0  # 解调门限 5dB
        is_connected = sinr_db > sinr_threshold_db

        # 吞吐量
        if is_connected:
            throughput_mbps = self.channel_model.compute_capacity(sinr_db)
        else:
            throughput_mbps = 0.0

        # ---- 计算奖励 ----
        connectivity_reward = 1.0 if is_connected else 0.0
        throughput_reward = min(throughput_mbps / 20.0, 1.0)  # 归一化，最大20Mbps
        power_level = self.current_power_level / 4.0  # 归一化
        energy_penalty = power_level * 0.1  # 功率越高惩罚越大

        total_reward = (
            self.cfg.WEIGHT_CONNECTIVITY * connectivity_reward
            + self.cfg.WEIGHT_THROUGHPUT * throughput_reward
            - self.cfg.WEIGHT_ENERGY * energy_penalty
        )

        # ---- 更新历史 ----
        self.history['sinr'].append(sinr_db)
        self.history['throughput'].append(throughput_mbps)
        self.history['connectivity'].append(1.0 if is_connected else 0.0)
        self.history['reward'].append(total_reward)
        self.history['channel'].append(self.current_channel)
        self.history['power'].append(self.current_power_dbm)

        self.step_count += 1
        done = self.step_count >= self.cfg.MAX_STEPS

        obs0, obs1 = self._get_obs_agent0(), self._get_obs_agent1()
        info = {
            'sinr_db': sinr_db,
            'throughput_mbps': throughput_mbps,
            'is_connected': is_connected,
            'channel': self.current_channel,
            'power_dbm': self.current_power_dbm,
            'jam_type': self.current_jam_type,
            'elevation_deg': loss_info['elevation_deg'],
        }

        return obs0, obs1, total_reward, done, info

    def _get_obs_agent0(self) -> np.ndarray:
        """
        Agent 0 (跳频决策) 的观测空间:
        - 当前信道one-hot编码 (10)
        - 各信道SINR估计 (10)
        - 干扰强度检测 (5)
        - 历史跳频决策 (10)
        - 信道质量历史 (10)
        """
        # 当前信道one-hot
        current_ch_onehot = np.zeros(self.cfg.NUM_CHANNELS, dtype=np.float32)
        current_ch_onehot[self.current_channel] = 1.0

        # 估算各信道SINR（基于干扰模型）
        channel_sinr = np.zeros(self.cfg.NUM_CHANNELS, dtype=np.float32)
        for ch in range(self.cfg.NUM_CHANNELS):
            interference = self.jamming_model.generate_interference(
                self.current_jam_type, ch, self.current_power_level
            )
            total_int = self.jamming_model.get_total_interference_power(interference)
            # 简化SINR估算
            channel_sinr[ch] = (self.current_power_dbm - 100) - total_int  # 简化路径损耗
            channel_sinr[ch] = np.clip(channel_sinr[ch] / 30, -1, 1)  # 归一化

        # 干扰强度检测（分5档）
        interference_now = self.jamming_model.generate_interference(
            self.current_jam_type, self.current_channel, self.current_power_level
        )
        max_jam = np.max(interference_now)
        jam_level = np.digitize(max_jam, bins=[-150, -100, -50, 0, 20])
        jam_detection = np.zeros(5, dtype=np.float32)
        jam_detection[min(jam_level, 4)] = 1.0

        # 历史信道选择
        channel_history_norm = self.channel_history / self.cfg.NUM_CHANNELS

        # 信道质量历史（SINR历史归一化）
        snr_history_norm = (self.snr_history + 30) / 60  # [-30, 30] -> [0, 1]

        return np.concatenate([
            current_ch_onehot,      # 10
            channel_sinr,           # 10
            jam_detection,          # 5
            channel_history_norm,   # 10
            snr_history_norm,       # 10
        ]).astype(np.float32)

    def _get_obs_agent1(self) -> np.ndarray:
        """
        Agent 1 (功率控制) 的观测空间:
        - 当前功率等级 (5)
        - SINR历史 (10)
        - 功率余量约束 (5)
        - 能耗历史 (10)
        """
        # 当前功率等级one-hot
        power_onehot = np.zeros(len(self.cfg.POWER_LEVELS), dtype=np.float32)
        power_onehot[self.current_power_level] = 1.0

        # SINR历史（与Agent0共享）
        snr_history_norm = (self.snr_history + 30) / 60

        # 功率余量约束（当前功率与最大功率的比例）
        power_margin = np.zeros(5, dtype=np.float32)
        power_ratio = self.current_power_level / 4.0
        margin_idx = int(power_ratio * 4)
        power_margin[min(margin_idx, 4)] = 1.0

        # 能耗历史（归一化）- 处理初始为空的情况
        power_history = list(self.history['power'][-10:]) if len(self.history['power']) > 0 else [30.0] * 10
        while len(power_history) < 10:
            power_history.insert(0, 30.0)
        energy_history_norm = (np.array(power_history) - 10) / 40  # [10, 50] -> [0, 1]

        return np.concatenate([
            power_onehot,           # 5
            snr_history_norm,        # 10
            power_margin,           # 5
            energy_history_norm,    # 10
        ]).astype(np.float32)

    @property
    def obs_dim_agent0(self) -> int:
        """Agent 0观测维度: 10 + 10 + 5 + 10 + 10 = 45"""
        return 45

    @property
    def obs_dim_agent1(self) -> int:
        """Agent 1观测维度: 5 + 10 + 5 + 10 = 30"""
        return 30


# ================================ 调试测试 ==================================
if __name__ == "__main__":
    print("=" * 60)
    print("卫星通信抗干扰仿真环境测试")
    print("=" * 60)

    cfg = SystemConfig()
    env = SatelliteCommEnv(cfg, seed=42)

    print(f"Agent 0 观测维度: {env.obs_dim_agent0}")
    print(f"Agent 1 观测维度: {env.obs_dim_agent1}")

    # 随机动作测试10步
    for step in range(10):
        action0 = np.random.randint(0, cfg.NUM_CHANNELS)
        action1 = np.random.randint(0, len(cfg.POWER_LEVELS))
        obs0, obs1, reward, done, info = env.step(action0, action1)
        print(
            f"Step {step+1:3d} | 信道={info['channel']:2d} | "
            f"功率={info['power_dbm']:.0f}dBm | "
            f"SINR={info['sinr_db']:6.2f}dB | "
            f"吞吐={info['throughput_mbps']:5.2f}Mbps | "
            f"连通={'是' if info['is_connected'] else '否'} | "
            f"干扰类型={info['jam_type']}"
        )

    print("\n环境测试通过!")