"""
FAST Calibration Library
========================

Contributors: wjlu, zhangjs
Last edited: 2026-04-18

A comprehensive library for calibrating data from the Five-hundred-meter Aperture 
Spherical radio Telescope (FAST).

Update plan:
- [ ] Polarization calibration and analysis.
- [ ] Visualization.
- [ ] Add more documentation and examples.



Required Documents
------------------
* T_noise.dat
* freq.dat
  These two files can be downloaded seasonally from fast.nao.cas.cn.
* obs_info.json
  User-provided observation information file (see obs_info.json.example).
* FAST_params.json
  Contains FAST gain coefficients and noise settings. This file should not be 
  modified casually (see FAST_params.json example).

Capabilities
------------
1. System Temperature (Tsys) Calculation
   * Folds calibration data to compute Tsys.
   * Input: Combined calibration FITS files from downsampled data.
   * CAUTION: Requires fullband data for frequency channel alignment.
   * Instrumental requirements: T_noise.dat and the corresponding freq.dat.

2. Zenith Angle and Gain Calculation
   * Computes the Zenith Angle (ZA) and the corresponding gain. 
   * FAST station coordinates are built-in within the get_ZA() function.
   * Input: Right Ascension (RA), Declination (Dec), and Topocentric MJD (MJD_topo).

3. Single Pulse Calibration
   * Calibrates single pulses using theTsys and gain computed above.
   * Input: Pulse object defined in SPanalysis_V2.py (for now)
   * the Pulse shall be performed cal_BW() to identify the spectral bandwidth using Gaussian-CDF hybrid method. 
   * Output: None (stored as properties of the Pulse object)

"""

import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
import pandas as pd
import json
import re
import os
from dataclasses import dataclass #Not that necessary
import warnings
import pytz
import datetime as dt
import ephem
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.coordinates import Angle
from astropy.time import Time
from erfa import ErfaWarning
#third-party libraries designed by zhangjs
from DeRFI import channel_zap_fft

#self-defined libraries
import SPanalysis_V2 as CUSPA
import logging

# 配置日志格式：包含时间、日志级别和具体消息
logging.basicConfig(
    level=logging.INFO, 
    format=f'[%(asctime)s] - %(funcName)s = %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

#preprocessing
def load_obs_info(obs_info_file):
    """
    Load the observation info JSON file
     - ${PATH} + ${obs_info.json}
    """
    with open(obs_info_file, 'r', encoding='utf-8') as f:
        obs_info = json.load(f)
    
    # 为每个日期的观测记录按MJD_start排序（通常已排序，但确保一下）
    for obsdate in obs_info:
        obs_info[obsdate].sort(key=lambda x: x['MJD_start'])
    
    return obs_info

def load_pulse_csv(pulse_csv_file):
    """
    Load the pulse CSV file (produced by Table_reduc.ipynb)
     - ${PATH} + ${pulse.csv}
    -------------------------
    Not necessary now
    -------------------------    
    """
    df = pd.read_csv(pulse_csv_file, dtype={'obsdate': str})
    return df

def get_obs_param(obsdate, obsmode, obs_info):
    """
    Get the observation parameters for a given date and mode
    from *obs_info*
    input:
     - obsdate: string; YYYYMMDD
     - obsmode: string; tracking (USUALLY) or onoff_1/onoff_2; (Not used)
    """
    if obsdate not in obs_info:
        return None
    
    obs_list = obs_info[obsdate]
    
    #print(obs_list)
    # 将obsmode转换为BurstNum索引
    # onoff_1对应第0条（BurstNum=0），onoff_2对应第1条（BurstNum=1）
    if obsmode.lower().startswith('onoff'):
        # 提取数字后缀
        if '_' in obsmode:
            burst_index = int(obsmode.split('_')[1]) - 1
        else:
            burst_index = 0
        
        # 找到对应索引的OnOff观测
        onoff_count = 0
        for obs_param in obs_list:
            if obs_param['ObsMode'].lower() == 'onoff':
                if onoff_count == burst_index:
                    return obs_param
                onoff_count += 1
        return None
    
    elif obsmode.lower() == 'tracking':
        # 找到Tracking观测
        for obs_param in obs_list:
            if obs_param['ObsMode'].lower() == 'tracking':
                return obs_param
        return None
    
    return None


def get_fast_params(beam_name, json_path="FAST_params.json"):
    """
    Load the FAST *internal params* JSON file
     - ${PATH} + ${FAST_params.json}
    
    input:
    -----------
     - beam_name : str; M01 ... M19
     - json_path : str; FAST_params.json (default and params. therein shall not be edited but could be added for other Noise Diode info)
        
    Returns:
    dict or None
    """
    # 1. 检查文件是否存在
    if not os.path.exists(json_path):
        logging.error(f"Failed to load FAST Internal Parameters: file {json_path} not found.")
        return None
    
    # 2. 读取 JSON
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        logging.error(f"Failed to load FAST Internal Parameters: {e}")
        return None
        
    # # 3. Regular the Beam name
    # beam_key = beam_name.upper()
    beam_key = beam_name 
    
    # 4. 获取并返回数据
    if beam_key in data:
        beam_data = data[beam_key]
        if beam_data is None:
            logging.warning(f"Warning: Beam {beam_key} has no data.")
        else:
            logging.info(f"Beam {beam_key} has data.")
        return beam_data
    else:
        logging.error(f"Failed to load FAST Internal Parameters: Beam {beam_key} not found.")
        return None

def RFI_mask(data, method='fft', threshold=1., Fdownsamp=1, saveopt=False, savepath='RFI_mask.txt'):
    '''
    RFI mask.
    input:
    -----------
     - data : DOWNSAMPED and COMBINED noise file; np.ndarray; (nsubint, nchan)
     - method : str; threshold or fft (default 'threshold')
     - threshold : float; default 1.0
     - Fdownsamp : int; default 1
     - saveopt : bool; default False
     - savepath : str; default 'RFI_mask.txt'
        
    '''

    nchan = data.shape[1] // Fdownsamp
    RFIzap = 100 #initial percentile

    if method == 'threshold':
        baseline_dataraw = np.sum(data, axis=0)
        data_bandpass = baseline_dataraw / np.max(baseline_dataraw)
        while RFIzap > 25:
            threshold = threshold + 0.1
            mask = np.argwhere(data_bandpass >= threshold * np.std(data_bandpass) + np.mean(data_bandpass))
            mask_down = np.unique(mask//Fdownsamp)
            RFIzap = len(mask_down) / nchan * 100.
            print('RFIzap = ', RFIzap, 'threshold = ', threshold)
    elif method == 'fft':
        while RFIzap > 25 and threshold > 0:
            mask = channel_zap_fft(data.T, threshold).mask
            mask = np.argwhere(mask).flatten()
            mask_down = np.unique(mask//Fdownsamp)
            threshold = threshold/2
            RFIzap = len(mask_down) / nchan * 100.
            print('RFIzap = ', RFIzap, 'threshold = ', threshold)
    # elif method == 'wavelet':
    #     basename = os.path.splitext(filename)[0]
    #     if os.path.exists(basename + '_rfifind.npy'):
    #         mask0 = np.load(basename + '_rfifind.npy', allow_pickle=True, encoding='bytes')
    #         mask = np.unique(np.concatenate(mask0[subint_start:subint_end]).ravel())
    #         # mask = np.unique(mask//Fdownsamp)
    #         RFIzap = len(mask) / nchan * 100.
    #         if RFIzap > 25:
    #             mask = np.unique(mask0[subint_start].ravel())
    #             # mask = np.unique(mask//Fdownsamp)
    #     else:
    #         mask = RFI_mask(data, method='threshold', threshold=basebandStd)
    else:
        logging.error(f"Invalid method: {method}. Please use 'threshold' or 'fft'.")
        mask = RFI_mask(data, method='threshold', threshold=basebandStd)

    # 如果saveopt为True，将mask保存为txt文件
    if saveopt:
        np.savetxt(savepath, mask, fmt='%d')
        logging.info(f'Mask saved to {savepath}')

    return mask

@dataclass
class FITSheaders:
    """FITS文件参数读取器 - 使用dataclass实现"""
    obsfreq: float
    obsnchan: int
    obsbw: float
    df: float
    Tsamp: float
    nsubint: int
    nsblk: int
    data: np.ndarray
    
    @classmethod
    def from_file(cls, filepath: str) -> 'FITSheaders':
        """从FITS文件读取参数"""
        with fits.open(filepath) as hdulist:
            hdr0 = hdulist[0].header
            hdr1 = hdulist[1].header
            data = hdulist[1].data['DATA']
        
        return cls(
            obsfreq=hdr0['OBSFREQ'],
            obsnchan=int(hdr0['OBSNCHAN']),
            obsbw=hdr0['OBSBW'],
            df=hdr1['CHAN_BW'],
            Tsamp=hdr1['TBIN'],
            nsubint=hdr1['NAXIS2'],
            nsblk=int(hdr1['NSBLK']),
            data=data
        )

def check_noise(data_params,tail=10,length=10):
    """
    Check the noise data cube.
    1. polarization averaged
    2. tail (unit: sub-int) of the combined data at cutoff
    3. length (unit: sub-int) of the combined data as appointed for manual check
    """
    # hdulist = fits.open(data_noise_combined)
    # hdu0,hdu1 = hdulist
    # hdr0,hdr1 = hdu0.header,hdu1.header
    # data_noise_combined = hdu1.data['DATA']
    # obsfreq = hdr0['OBSFREQ']
    data = data_params.data
    obsnchan = data_params.obsnchan
    #print(obsnchan,data_noise_combined.shape)

    data_tail = data.reshape((data.shape[0],data.shape[1]//obsnchan, obsnchan))[-tail:-tail+length,:,:].reshape((-1,obsnchan))
    plt.imshow(data_tail.T,cmap='hot',origin='lower')
    return data.shape[0] - tail

def noise_fold(data_noise_combined,Duration_noise,Noise_phase=2048,Noise_cutoff = None,P_noise=0.201326592,duty_cycle_noise = .5, Tdsamp=8,Fdsamp=8):
    """
    Fold the noise data cube.
    0. polarization averaged by Downsampling 
    1. Fold based on the noise info
    Input: 
        - data_noise_combined: the path of noise data cube file
        - Duration_noise: the duration of the noise data cube
        - noise_cutoff: the cutoff subint of the noise data cube
    """
    #read the header (astropy)
    # hdulist = fits.open(data_noise_combined)
    # hdu0,hdu1 = hdulist
    # hdr0,hdr1 = hdu0.header,hdu1.header
    # data_noise_combined = hdu1.data['DATA']
    # obsfreq = hdr0['OBSFREQ']
    # obsnchan = int(hdr0['OBSNCHAN'])
    # obsbw = hdr0['OBSBW']
    # df = hdr1['CHAN_BW']
    # Tsamp = hdr1['TBIN']
    # nsubint = hdr1['NAXIS2']
    # nsblk = int(hdr1['NSBLK'])
    params = FITSheaders.from_file(data_noise_combined)
    data_noise_combined = params.data
    obsfreq = params.obsfreq
    obsnchan = params.obsnchan
    obsbw = params.obsbw
    df = params.df
    Tsamp = params.Tsamp
    nsubint = params.nsubint
    nsblk = params.nsblk
    print('Input seems OK. Data Loaded.')

    #digitize the noise diode
    Noise_nsub = int(P_noise/Tsamp)
    Noise_num = int(Duration_noise/P_noise)
    
    nsub_cutoff = int(Noise_num * (Noise_nsub/nsblk))
    nsub_cutoff = Noise_cutoff if Noise_cutoff is not None else nsub_cutoff
    #cutoff the data and reshape it to time-freq 2D sequence
    data_cutoff = data_noise_combined.reshape((data_noise_combined.shape[0],data_noise_combined.shape[1]//obsnchan, obsnchan))[:nsub_cutoff,:,:].reshape((-1,obsnchan))
    print(f'{nsub_cutoff //(Noise_nsub//nsblk)} cycles are folded in total: {nsub_cutoff*nsblk*Tsamp} sec')
    print('Data is Reshaped into time-frequency 2D sequence.')
    #Fold
    Tsamples,nchan = data_cutoff.shape
    #data_noise_dsamp = data_cutoff.reshape(Tsamples//Tdsamp,Tdsamp,nchan//Fdsamp,Fdsamp).sum(axis=(1,3))
    data_noise_folded = data_cutoff.reshape(Tsamples//Noise_nsub,Noise_nsub,nchan).sum(axis=0)
    # plt.imshow(data_noise_folded,cmap='hot',origin='lower',aspect='auto')
    # plt.title('Folded calibration file')
    # plt.show()

    #RFI removal on raw data
    print('RFI removal using ON Phase:')
    mask_ON = RFI_mask(data_noise_folded[:Noise_phase,:], method='fft')  # ON Phase
    print('RFI removal using OFF Phase:')
    mask_OFF = RFI_mask(data_noise_folded[Noise_phase:,:], method='fft')  # OFF Phase
    print(f'{len(mask_ON)/obsnchan*100:.2f}% of channels are masked in ON Phase, {len(mask_OFF)/obsnchan*100:.2f}% of channels are masked in OFF Phase.')
    mask = np.array(list(set(mask_ON) & set(mask_OFF)))  # filter the mask channel
    #Maskchannel = np.unique(mask//Fdsamp)
    data_noise_folded_masked = np.ma.masked_array(data_noise_folded.copy())
    data_noise_folded_masked[:, mask] = np.ma.masked
    plt.figure(dpi=300)
    plt.imshow(data_noise_folded_masked.T,cmap='hot',origin='lower')

    return data_noise_folded_masked


def noise_fold_V2(data_noise_combined, Duration_noise, contaminated_range=None, Noise_phase=2048, Noise_cutoff=None, P_noise=0.201326592, duty_cycle_noise=.5, Tdsamp=8, Fdsamp=8):
    """
    保持原始 3D (nsubint, nsblk, nchan) 逻辑的折叠函数。
    """
    
    params = FITSheaders.from_file(data_noise_combined)
    data_noise_combined = params.data  # 原始三维数组: (nsubint, nsblk, obsnchan)
    obsnchan = params.obsnchan
    Tsamp = params.Tsamp
    nsblk = params.nsblk
    print(f"Successfully loaded data.")
    logger.info(f"Original data shape (nsub, nsblk, nchan): {data_noise_combined.shape}")
    # 1. 确定原始 cutoff (尾部截断)
    Noise_nsub = int(P_noise / Tsamp) # 周期总样点数 (4096)
    Noise_num = int(Duration_noise / P_noise) # 总周期数
    
    # 原始逻辑：计算需要保留的 subint 数量
    nsub_cutoff = int(Noise_num * (Noise_nsub / nsblk))
    if Noise_cutoff is not None:
        nsub_cutoff = Noise_cutoff
    
    # 执行尾部截断（在三维上操作）
    data_limited =  data_noise_combined.reshape((data_noise_combined.shape[0],data_noise_combined.shape[1]//obsnchan, obsnchan))[:nsub_cutoff, :, :]
    logger.info(f"After tail cutoff (nsub_cutoff={nsub_cutoff}): {data_limited.shape}")

    # 2. 剪除受污染的周期 (在 Subint 维度操作)
    if contaminated_range is not None:
        idx_0, idx_1 = contaminated_range
        
        # 将样点索引转换为 Subint 索引
        subint_0 = idx_0 // nsblk
        subint_1 = idx_1 // nsblk
        print('-'*20)
        logger.info(f"FRB contamination detected: Subint {subint_0} to {subint_1} (Time: {idx_0*Tsamp:.3f} s to {idx_1*Tsamp:.3f} s)")
        print('-'*20)
        # 如果污染在范围内，执行剪除
        if subint_0 < data_limited.shape[0]:
            part_before = data_limited[:subint_0, :, :]
            if subint_1 < data_limited.shape[0]:
                part_after = data_limited[subint_1:, :, :]
                data_cleaned = np.concatenate([part_before, part_after], axis=0)
            else:
                data_cleaned = part_before
        else:
            data_cleaned = data_limited

        logger.info(f"Post-contamination removal shape: {data_cleaned.shape}")
        logger.debug(f"Removed range (subints): {idx_0//nsblk} to {idx_1//nsblk}")
    else:
        data_cleaned = data_limited
        print("No contamination range provided, skipping removal.")

    # 3. 展平并折叠
    # 将剩下的干净 Subints 展平为 (Total_samples, nchan)
    data_flattened = data_cleaned.reshape((-1, obsnchan))
    logger.info(f"Flattened 2D shape for folding: {data_flattened.shape}")
    # 再次确保是周期的整数倍
    num_clean_cycles = data_flattened.shape[0] // Noise_nsub
    data_to_fold = data_flattened[:num_clean_cycles * Noise_nsub, :]
    
    logger.info(f"Total {num_clean_cycles} clean cycles remain for folding.")

    # 折叠逻辑
    data_noise_folded = data_to_fold.reshape(num_clean_cycles, Noise_nsub, obsnchan).mean(axis=0)

    # combine the ON and OFF phase mask
    logger.info('RFI removal using ON Phase:')
    mask_ON = RFI_mask(data_noise_folded[:Noise_phase,:], method='fft')  # ON Phase
    logger.info('RFI removal using OFF Phase:')
    mask_OFF = RFI_mask(data_noise_folded[Noise_phase:,:], method='fft')  # OFF Phase
    logger.info(f"{len(mask_ON)/obsnchan*100:.2f}% of channels are masked in ON Phase, {len(mask_OFF)/obsnchan*100:.2f}% of channels are masked in OFF Phase.")
    mask = np.array(list(set(mask_ON) & set(mask_OFF)))  # filter the mask channel
    #Maskchannel = np.unique(mask//Fdsamp)
    
    data_noise_folded_masked = np.ma.masked_array(data_noise_folded.copy())
    data_noise_folded_masked[:, mask] = np.ma.masked
    plt.figure(dpi=300)
    plt.imshow(data_noise_folded_masked.T,cmap='hot',origin='lower')

    return data_noise_folded_masked,mask

#get ON and OFF phase
def get_Tsys_ND(data_params,data_noise_folded_masked,Noise_phase,TcalFile, FreqFile):
    """
    Get the Tsys from the folded data cube.
    Input:
        - data_params: the FITSheaders object of the noise data cube.
        - data_noise_folded_masked: the masked noise data cube generated from noise_fold().
        - Noise_phase: the phase of the noise data cube to be used for Tsys calculation.
        - TcalFile: the Tcal file.
        - FreqFile: the freq file.
    Output:
        - freq and Tsys
        - Original channel resolution
    """
    
    def cut_badpix(Tcal):
        '''
        screen the bad pixels in the Tcal array.
        The bad pixel is *USUALLY* the first time sampling point.
        '''
        masked = np.ma.masked_array(Tcal)
        masked[0, :] = np.ma.masked #
        return masked
    
 
    def mainfunc(ON_mean,ON_std,OFF_mean,OFF_std,mode='Off'):
        '''
        calculate the Tsys from the ON and OFF mean.
        Input:
            - ON_mean: the ON of the noise data cube.
            - OFF_mean: the OFF of the noise data cube.
        Output:
            - Tsys: the Tsys of the noise data cube.
            - Tsys_err: the Tsys error of the noise data cube.
        '''
        if mode == 'Off':
            bkg,bkg_std = OFF_mean,OFF_std
        else:
            bkg,bkg_std = ON_mean,ON_std
        ratio = bkg /(ON_mean - OFF_mean)
        err_prop = np.sqrt((ON_mean / (ON_mean - OFF_mean)**2)**2 * ON_std **2 + (OFF_mean/ (ON_mean - OFF_mean)**2)**2 * OFF_std **2) #exactly the same formula
        
        return ratio,err_prop
    
    
    ON_phase_downsamp = cut_badpix(data_noise_folded_masked[:Noise_phase,:])
    OFF_phase_downsamp = cut_badpix(data_noise_folded_masked[Noise_phase:,:])

    ON_phase_mean, ON_phase_std = ON_phase_downsamp.mean(axis=0), ON_phase_downsamp.std(axis=0)
    OFF_phase_mean, OFF_phase_std = OFF_phase_downsamp.mean(axis=0), OFF_phase_downsamp.std(axis=0)

    #read the seasonal noise diode calibration file
    #Tcal_high_202503:'/Users/bao/Library/Mobile Documents/com~apple~CloudDocs/Research/code/Babystep/cal/T_noise_W_high_01a.dat'
    obsnchan = data_params.obsnchan
    with open(TcalFile, 'r') as file:
        Tcal = np.ma.masked_array([float(x) for line in file.readlines() for x in line.split()])
        Tcal[0] = np.ma.masked
        Tcal = Tcal.reshape(obsnchan,len(Tcal)//obsnchan).mean(axis=1)
    with open(FreqFile, 'r') as file:
        freq = np.ma.masked_array([float(x) for line in file.readlines() for x in line.split()])
        freq[0] = np.ma.masked
        freq = freq.reshape(obsnchan,len(freq)//obsnchan).mean(axis=1)

    #get Tsys
    ratio,err_prop = mainfunc(ON_phase_mean,ON_phase_std,OFF_phase_mean,OFF_phase_std,mode='On')
    TsysOn = Tcal * ratio
    TsysOn_err = Tcal * err_prop
    ratio,err_prop = mainfunc(ON_phase_mean,ON_phase_std,OFF_phase_mean,OFF_phase_std,mode='Off')
    TsysOff = Tcal * ratio
    TsysOff_err = Tcal * err_prop
    
    logger.info(f"Successfully calculated Tsys (ON & OFF). Choose OFF phase for most circumstances before next step.")
    
    return freq, TsysOn, TsysOn_err, TsysOff, TsysOff_err


# ===========================
# Write and Read Freq_Tsys.txt if needed.
def save_freq_tsys(filepath, freq, Tsys, Tsys_err):
    """
    保存 freq_Tsys.txt 文件，包含 freq 和 Tsys 列
    - original channel resolution;
    """
    freq_export = np.ma.filled(freq, np.nan)
    Tsys_export = np.ma.filled(Tsys, np.nan)
    Tsys_err_export = np.ma.filled(Tsys_err, np.nan)
    with open(filepath, 'w') as f:
        for fr, ts, ts_err in zip(freq_export, Tsys_export, Tsys_err_export):    
            # 写入时保留足够精度
            f.write(f'{fr:.10f}\t{ts:.10f}\t{ts_err:.10f}\n')

def read_freq_tsys(filepath):
    """
    读取包含 nan 的 freq_Tsys.txt 文件，并将其恢复为 masked_array
    """
    try:
        # np.loadtxt 默认可以识别 'nan' 为 np.nan
        data = np.loadtxt(filepath)
        
        # 分离两列
        freq_data = data[:, 0]
        Tsys_data = data[:, 1]
        Tsys_err_data = data[:, 2]
        
        # 使用 np.ma.masked_invalid 将数据中的 np.nan 自动转换为 mask
        # 这样就还原了之前的 masked_array 结构
        freq_masked = np.ma.masked_invalid(freq_data)
        Tsys_masked = np.ma.masked_invalid(Tsys_data)
        Tsys_err_masked = np.ma.masked_invalid(Tsys_err_data)
        
        return freq_masked, Tsys_masked, Tsys_err_masked
        
    except Exception as e:
        print(f"读取文件出错: {e}")
        return None, None, None
# ===========================

#Get Gain from Zenith Angle
TIMEZONE = pytz.timezone('Asia/Shanghai')
YMDHMS_FMT = '%Y-%m-%d %H:%M:%S.%f'
YMD_FMT = '%Y-%m-%d'
HMS_FMT = '%H:%M:%S.%f'
DECJ_ZA0 = 25.652939  # 转换为数值

# 初始化观测台（仅做一次）
_DAWODANG = None

def _init_observer():
    """初始化观测台信息，缓存以避免重复创建"""
    global _DAWODANG
    if _DAWODANG is None:
        warnings.filterwarnings('ignore', category=ErfaWarning)
        _DAWODANG = ephem.Observer()
        _DAWODANG.lat = '25.652939'
        _DAWODANG.lon = '106.8609444'
        _DAWODANG.horizon = '63.6'
        _DAWODANG.pressure = 925
        _DAWODANG.elevation = 1110.0288
        _DAWODANG.temp = 25
        logger.info(f"Successfully initialized observer (DaWoDang for FAST station only).")
    return _DAWODANG

def _set_pointing(ref_raj, ref_decj):
    """解析赤道坐标输入"""
    try:
        ra = float(ref_raj)
        dec = float(ref_decj)
        pointing = SkyCoord(ra, dec, unit=('deg', 'deg'))
    except (ValueError, TypeError):
        try:
            pointing = SkyCoord(ref_raj, ref_decj, unit=('hourangle', 'deg'))
        except Exception:
            raise ValueError('Invalid input for reference pointing')
    
    return pointing.ra.deg, pointing.dec.deg

def get_ZA(ra, dec, smjd, offset_time=0):
    """
    计算天顶角
    
    参数:
        ra: 赤经（度或时角格式）
        dec: 赤纬（度）
        smjd: 修正儒略日
        offset_time: 时间偏移（秒，默认为0）
    """
    dawodang = _init_observer()
    
    # 解析坐标
    RA2, DEC2 = _set_pointing(ra, dec)
    
    # 时间处理（避免重复的时区转换）
    t_header = Time(smjd, format='mjd', scale='utc', precision=6)
    start_time_utc = t_header.utc.datetime
    start_time_bj = start_time_utc.replace(tzinfo=pytz.utc).astimezone(TIMEZONE)
    
    # 简化坐标转换
    ref_ej2000 = ephem.Equatorial(ra, dec, epoch=ephem.J2000)
    ref_ejobs = ephem.Equatorial(ref_ej2000, epoch=start_time_utc)
    
    # 使用 SkyCoord 简化转换链
    src_coord = SkyCoord(str(ref_ejobs.ra), str(ref_ejobs.dec), unit=('deg', 'deg'))
    decjobs_deg = src_coord.dec.deg
    decjobs_str = src_coord.dec.to_string(sep=':', precision=1)
    
    # 计算过中时间
    src = ephem.FixedBody()
    src._ra = '00:00:00'
    src._dec = decjobs_str
    dawodang.date = start_time_utc.strftime(YMD_FMT)
    src.compute(dawodang.date)
    
    ttrans = dawodang.next_transit(src)
    ttrans_local = pytz.utc.localize(ttrans.datetime()).astimezone(TIMEZONE).replace(tzinfo=None)
    
    # 计算时间差和赤经修正
    delta = ttrans_local - start_time_utc
    delta_final = delta + dt.timedelta(seconds=float(offset_time) * decjobs_deg)
    
    # J2000 坐标计算
    H0J2000 = ephem.Equatorial(src._ra, decjobs_str, epoch=ephem.J2000)
    H0_deltara_rad = ephem.Equatorial(H0J2000, epoch=str(start_time_utc)).ra
    H0_deltara_sec = Angle(float(H0_deltara_rad), unit=u.rad).hour * 3600.0 * np.cos(np.radians(decjobs_deg))
    
    # 计算观测时刻的赤经
    H24 = dt.datetime(start_time_utc.year, start_time_utc.month, start_time_utc.day, 23, 59, 59)
    RaJobs = H24 - delta_final + dt.timedelta(hours=8)
    
    src._ra = str(RaJobs).split(' ')[-1]
    src.compute(dawodang.date)
    
    dtrans = dawodang.next_transit(src)
    dtrans_local = pytz.utc.localize(dtrans.datetime()).astimezone(TIMEZONE)
    Delta_ra = dtrans_local - start_time_bj - dt.timedelta(seconds=H0_deltara_sec)
    
    RaJobs -= Delta_ra
    
    # 最终坐标转换
    EJobs = ephem.Equatorial(RaJobs.strftime(HMS_FMT), decjobs_str, epoch=start_time_utc)
    EJ2000 = ephem.Equatorial(EJobs, epoch=ephem.J2000)
    
    # 计算天顶角
    S1 = SkyCoord(EJ2000.ra, DECJ_ZA0, unit=('rad', 'deg'), frame='icrs')
    S2 = SkyCoord(ra=RA2*u.degree, dec=DEC2*u.degree)
    
    ZA = round(S1.separation(S2).deg, 4)
    
    print(f'From Source({RA2:.3f},{DEC2:.3f}) to ZA=0deg({float(S1.ra.deg):.3f},{float(S1.dec.deg):.3f}),'
          f' ZA(deg)={ZA}')
    
    return ZA


#func: get_gain
def get_gain(za_deg, beam='M01', mode='avg', json_path="FAST_params.json"):
    """
    计算天线增益
    
    参数:
        za_deg: 天顶角 (度)
        beam: 波束名称 (default: 'M01')
        mode: 'avg' 返回平均值, 'all' 返回所有频率
        json_path: 参数文件路径
    
    返回:
        mode='avg': (gain_mean, gain_err_mean)
        mode='all': (gain_array, gain_err_array)
    """
    G0 = 25.6  # 基准增益 K/Jy
    ZA_THRESHOLD = 26.4  # 天顶角阈值 (度)


    beam_data = get_fast_params(beam, json_path)
    if beam_data is None:
        return None
    
    frequencies = sorted([f for f in beam_data.keys() if f.isdigit()], key=int)
    gain_list = []
    gain_err_list = []
    
    for freq in frequencies:
        p = beam_data[freq]
        a, b, c = p['A'], p['B'], p['C']
        a_err, b_err, c_err = p['A_err'], p['B_err'], p['C_err']
        
        # 计算效率
        if za_deg < ZA_THRESHOLD:
            eta = a * za_deg + b
            eta_err = a_err * za_deg + b_err
        else:
            eta = c * za_deg + b + (a - c) * ZA_THRESHOLD
            eta_err = c_err * za_deg + b_err + (a_err - c_err) * ZA_THRESHOLD
        
        gain_list.append(G0 * eta)
        gain_err_list.append(G0 * eta_err)
    
    gain = np.array(gain_list)
    gain_err = np.array(gain_err_list)
    
    # 打印结果
    freq_labels = [f"{f}MHz" for f in frequencies]
    print("Freq | " + " | ".join(freq_labels))
    print("Gain(K/Jy) | " + " | ".join(f"{g:.3f}" for g in gain))
    print(f"AVG= {gain.mean():.3f} +/- {gain_err.mean():.3f}")
    
    return (gain, gain_err) if mode == 'all' else (gain.mean(), gain_err.mean())


def get_nearest_gain(freq_mhz, gains, errs):
    """
    为任意频率找最近的标准频率点，返回对应的增益
    
    参数:
        freq_mhz: 观测频率 (MHz)，可以是标量或数组
        gains: 增益数组 (对应9个标准频率)
        errs: 增益误差数组 (对应9个标准频率)
    
    返回:
        (nearest_freq, gain, err): 最近频率点、增益、增益误差
        若输入为数组，则返回的nearest_freq、gain、err均为同形状数组
    
    例子:
        >>> gains, errs = get_gain(30.0, beam='M01', mode='all')
        >>> nearest_freq, gain, err = get_nearest_gain(1075.5, gains, errs)
        >>> # 支持向量化
        >>> freqs = np.array([1075.5, 1200.0])
        >>> nearest_freqs, gains, errs = get_nearest_gain(freqs, gains, errs)
    """
    STANDARD_FREQS = np.array([1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400, 1450])  # MHz
    
    freq_mhz = np.asarray(freq_mhz)
    # 计算每个频率与标准频率的差值，形状为 (*freq_mhz.shape, len(STANDARD_FREQS))
    diffs = np.abs(STANDARD_FREQS - freq_mhz[..., np.newaxis])
    # 找到最近的标准频率索引，形状与freq_mhz相同
    nearest_idx = np.argmin(diffs, axis=-1)
    
    # 根据索引提取最近频率、增益和误差，保持输入形状
    nearest_freq = np.asarray(STANDARD_FREQS)[nearest_idx]
    gain = np.asarray(gains)[nearest_idx]
    err = np.asarray(errs)[nearest_idx]
    
    return nearest_freq, gain, err


'''
--------------------------------------------
Single Pulse Calibration MAJOR functions
'''
#try relative error
#try relative error
def FAST_cal(pulse,Tsys,Tsys_err,gains,gains_err,low_pctl=0.05,up_pctl=0.95,mode='avg'):
    '''
    Calculate the flux of each pulse profile, across the observing band.
    - Errors are propagated as absolute error, which is more robust on Tsys and Gain flunctuation
    - input: 
        - Tsys & Tsys_err: from get_Tsys() in FASTcal.py or read from freq_Tsys.txt (also in FASTcal.py)
        - gains & gains_err: from get_gain() in FASTcal.py
        - pulse: pulse stored and pre-processed in SPanalysis_V2.py (for now) as a class, **after toa_split() and cal_BW()**
    - output (all stored as properties: CAL_gauss and CAL_cdf): 
        - flux & flux_err: freq-averaged flux of each pulse profile, across the observing band
    '''
    data_downsamp = pulse.downsamp_data()
    freq_fullband,bandpass,width,profile = pulse.downsamp_bpprof()
    _,_,flag_coldsky = pulse.find_coldsky(profile)
    baseline = np.mean(pulse.baseline_data,axis=0).transpose().astype(np.float64)
    std_baseline = np.std(pulse.baseline_data,axis=0).transpose().astype(np.float64)

    Tsys = Tsys.reshape(Tsys.shape[0]//pulse.Fdownsamp,pulse.Fdownsamp).mean(axis=1)
    Tsys_err = Tsys_err.reshape(Tsys_err.shape[0]//pulse.Fdownsamp,pulse.Fdownsamp).mean(axis=1)
    nearest_freq, gain, gain_err = get_nearest_gain(freq_fullband, gains, gains_err)  
    SEFD = Tsys/gain
    SEFD_err = np.sqrt((1/gain)**2 * Tsys_err**2 + (Tsys/gain**2)**2 * gain_err**2)
    pctl = np.sqrt(2 * np.log(1/abs(1-(up_pctl-low_pctl)))) 
    
    
    
    def get_flux(snr_peak,data_pulse_TF,freq_low_index,freq_upp_index,baseline_data,baseline,std_baseline, SEFD, SEFD_err,data_downsamp):
        with np.errstate(divide='ignore', invalid='ignore'):
            flux_BW = np.ma.masked_invalid(((data_pulse_TF-baseline)/baseline) * SEFD)[:,freq_low_index:freq_upp_index+1]
            baseline_BW_cal = np.ma.masked_invalid(((baseline_data-baseline)/baseline) * SEFD)[:,freq_low_index:freq_upp_index+1]
        std_baseline_BW_cal = np.std(baseline_BW_cal,axis=0).transpose().astype(np.float64)
        
        
        peak_BW = flux_BW.max(axis=0)
        area_BW = np.sum(flux_BW,axis=0)
        Weff = abs(area_BW / peak_BW)
        #print(peak_BW)
        #peak_err = std_baseline
        if (flux_BW.shape[0] > pulse.baseline_data.shape[0]): #which means pulse width is larger than selected cold-sky region
            print('Maybe a wide burst. Apply the simplified error.')
            area_err = (np.sqrt(Weff) * std_baseline_BW_cal) #std_TdWeff
        else:
            # rebin the baseline to match the pulse bandwidth (using downsampled data)
            block_baseline_rebin = int(np.ceil(min(flag_coldsky, 1-flag_coldsky) * data_downsamp.shape[0]/flux_BW.shape[0]) * flux_BW.shape[0])#index
            baseline_rebin = data_downsamp[:block_baseline_rebin,:] if flag_coldsky < .5 else data_downsamp[-block_baseline_rebin:,:]
            baseline_rebin = baseline_rebin.reshape(baseline_rebin.shape[0]//flux_BW.shape[0],flux_BW.shape[0],baseline_rebin.shape[1]).sum(axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                baseline_rebin_cal = np.ma.masked_invalid(((baseline_rebin-baseline)/baseline) * SEFD)[:,freq_low_index:freq_upp_index+1]
            #print(Weff)
           
            area_err = np.sqrt(baseline_rebin_cal.shape[0]) * np.std(baseline_rebin_cal,axis=0).transpose().astype(np.float64)
        if snr_peak < 20:
            area_err = (np.sqrt(Weff) * std_baseline_BW_cal)

        flux = flux_BW.mean(axis=1) # freq-averaged flux of single pulse profile, unit: Jy
        flux_err_masked = np.ma.masked_invalid(flux[:,np.newaxis] * np.sqrt((std_baseline/data_pulse_TF)**2 + (std_baseline/baseline)**2 + (SEFD_err/SEFD)**2))[:,freq_low_index:freq_upp_index+1]
        #flux_err = np.sqrt(np.sum(flux_err_masked**2,axis=1))/flux_err_masked[:,freq_low_index:freq_upp_index+1].count(axis=1) #unit: Jy
        flux_err = flux_err_masked.mean(axis=1) #unit: Jy

        SNRp = (peak_BW/std_baseline_BW_cal).mean()
        SNRf = (area_BW/area_err).mean()
        fluence = area_BW * pulse.tsamp * pulse.Tdownsamp #unit: Jy s
        fluence_err = area_err * pulse.tsamp * pulse.Tdownsamp #unit: Jy s
        
        precision = len(str(pulse.tsamp*pulse.Tdownsamp*1e3).split('.')[1])
        Weff = round(Weff.mean() * pulse.Tdownsamp * pulse.tsamp * 1000,precision) #Unit: ms
        
        #fluence_err = fluence * np.sqrt((area_err/area_BW)**2 + (std_baseline_BW_cal/peak_BW)**2 + (np.sqrt(flux_err_masked)/flux_BW)**2).mean(axis=0)
        #print(flux.shape,flux_err.shape,fluence.shape,fluence_err.shape)
        return flux,flux_err,fluence,fluence_err,SNRp,SNRf,Weff


    fit_params,pulse_list,burstnum,BurstLabel, snr_peak, snr_burst = pulse.split_toas
    if fit_params is None: 
        print('Raw TOA not detected! Now use the raw TOA to calculate the flux.')
    CALlist_g = []
    CALlist_c = []
    for i,pulsefile in enumerate(pulse_list):
        xaxis = pulsefile[:,0]#* tsamp * 1000 * Tdownsamp - 100     #Time
        intensity = pulsefile[:,1]
        data_pulse_TF = data_downsamp[xaxis.astype(int),:]
        snr_peak = snr_peak[i]
        #data_pulse_TF_err = data
        # identify the bandwidth
        mu, sigma = pulse.BW_gauss[i][0]
        freq_low_gauss_index = np.abs(freq_fullband - (mu - pctl * sigma)).argmin()
        freq_upp_gauss_index = np.abs(freq_fullband - (mu + pctl * sigma)).argmin()
        BW_gauss = 2 * pctl * sigma
        mu_err,sigma_err = pulse.BW_gauss[i][1]
        LowFreq_err_gauss = np.sqrt(mu_err**2 + (pctl * sigma_err)**2)
        UppFreq_err_gauss = np.sqrt(mu_err**2 + (pctl * sigma_err)**2)
        BW_err_gauss = (min(mu + pctl * sigma + UppFreq_err_gauss, freq_fullband[-1]) - max(mu - pctl * sigma - LowFreq_err_gauss, freq_fullband[0])) - BW_gauss

        freq_low_cdf,freq_upp_cdf = pulse.BW_cdf[i][0]
        freq_low_cdf_index = np.abs(freq_fullband - freq_low_cdf).argmin()
        freq_upp_cdf_index = np.abs(freq_fullband - freq_upp_cdf).argmin()
        LowFreq_cdf_err, UppFreq_cdf_err = pulse.BW_cdf[i][1]
        BW_cdf = freq_upp_cdf - freq_low_cdf
        BW_err_cdf = (min(freq_upp_cdf + UppFreq_cdf_err, freq_fullband[-1]) - max(freq_low_cdf - LowFreq_cdf_err, freq_fullband[0])) - BW_cdf


        #if mode == 'avg': waiting for updates (maybe never come)
        CALresult_G = list(get_flux(snr_peak,data_pulse_TF,freq_low_gauss_index,freq_upp_gauss_index,pulse.baseline_data,baseline,std_baseline, SEFD, SEFD_err,data_downsamp))
        #CALresult_G[3] = np.sqrt(CALresult_G[3]**2 + (CALresult_G[2]*BW_err_gauss/BW_gauss)**2)
        CALresult_C = list(get_flux(snr_peak,data_pulse_TF,freq_low_cdf_index,freq_upp_cdf_index,pulse.baseline_data,baseline,std_baseline, SEFD, SEFD_err,data_downsamp))
        #CALresult_C[3] = np.sqrt(CALresult_C[3].mean()**2 + (CALresult_C[2].mean()*BW_err_cdf/BW_cdf)**2)
        CALlist_g.append(CALresult_G)
        CALlist_c.append(CALresult_C)

    pulse.CAL_gauss = CALlist_g
    pulse.CAL_cdf = CALlist_c

def FAST_cal_old(pulse,Tsys,Tsys_err,gains,gains_err,low_pctl=0.05,up_pctl=0.95,mode='avg'):
    '''
    Calculate the flux of each pulse profile, with freq-averaged Tsys and Gain.
    - Errors are propagated by relative error, which is more robust under the Flat-spectra assumption
    - input: 
        - Tsys & Tsys_err: from get_Tsys() in FASTcal.py or read from freq_Tsys.txt (also in FASTcal.py)
        - gains & gains_err: from get_gain() in FASTcal.py
    '''
    data_downsamp = pulse.downsamp_data()
    freq_fullband,bandpass,width,profile = pulse.downsamp_bpprof()
    _,_,flag_coldsky = pulse.find_coldsky(profile)
    baseline = np.mean(pulse.baseline_data,axis=0).transpose().astype(np.float64)
    std_baseline = np.std(pulse.baseline_data,axis=0).transpose().astype(np.float64)

    Tsys = Tsys.mean()
    Tsys_err = Tsys_err.mean()
    gain = gains.mean()
    gain_err = gains_err.mean()
    SEFD = Tsys/gain
    SEFD_err = np.sqrt((1/gain)**2 * Tsys_err**2 + (Tsys/gain**2)**2 * gain_err**2)
    pctl = np.sqrt(2 * np.log(1/abs(1-(up_pctl-low_pctl)))) 
    
    def get_flux(data_pulse_TF,freq_low_index,freq_upp_index,baseline_data,baseline,std_baseline, SEFD, SEFD_err,data_downsamp):
        baseline = (baseline_data[:,freq_low_index:freq_upp_index+1].mean(axis=1)).mean()
        std_baseline = baseline_data[:,freq_low_index:freq_upp_index+1].mean(axis=1).std()
        
        data_pulse = data_pulse_TF[:,freq_low_index:freq_upp_index+1].mean(axis=1)#freq-averaged pulse profile

        with np.errstate(divide='ignore', invalid='ignore'):
            flux = np.ma.masked_invalid(((data_pulse-baseline)/baseline) * SEFD) #unit: Jy
            flux_err = flux * np.sqrt((std_baseline/data_pulse)**2 + (std_baseline/baseline)**2 + (SEFD_err/SEFD)**2) #unit: Jy
        peak = flux.max()
        area = flux.sum()
        Weff = abs(area / peak)

        if len(data_pulse) > pulse.baseline_data.shape[0]: #which means pulse width is larger than selected cold-sky region
            print('Maybe a wide burst. Apply the simplified error.')
            area_err = (np.sqrt(Weff) * std_baseline) #std_TdWeff
        else:
            block_baseline_rebin = int(np.ceil(min(flag_coldsky, 1-flag_coldsky) * data_downsamp.shape[0]/data_pulse_TF.shape[0]) * data_pulse_TF.shape[0])#index
            baseline_rebin = data_downsamp[:block_baseline_rebin,:] if flag_coldsky < .5 else data_downsamp[-block_baseline_rebin:,:]
            baseline_rebin = baseline_rebin.reshape(baseline_rebin.shape[0]//data_pulse_TF.shape[0],data_pulse_TF.shape[0],baseline_rebin.shape[1]).sum(axis=1)
            
            with np.errstate(divide='ignore', invalid='ignore'):
                baseline_rebin_cal = np.ma.masked_invalid(((baseline_rebin-baseline)/baseline) * SEFD)[:,freq_low_index:freq_upp_index+1].mean(axis=1)
            
            #plt.show()
            area_err = np.sqrt(len(flux)) * np.std(baseline_rebin_cal).transpose().astype(np.float64)
        area_err = (np.sqrt(Weff) * std_baseline/baseline * SEFD) #std_TdWeff
        

        SNRp = peak/std_baseline
        SNRf = area/area_err
        fluence = area * pulse.tsamp * pulse.Tdownsamp #unit: Jy s
        #fluence_err = area_err * pulse.tsamp * pulse.Tdownsamp #unit: Jy s
        fluence_err = fluence * np.sqrt((area_err/area)**2 + (std_baseline/baseline)**2 + (flux_err/flux)**2).mean() #relative error
        #print(len(flux),len(flux_err),len(fluence),len(fluence_err))
        return flux,flux_err,fluence,fluence_err,SNRp,SNRf

    fit_params,pulse_list,burstnum,BurstLabel, snr_peak, snr_burst = pulse.split_toas
    CALlist_g = []
    CALlist_c = []
    if fit_params is None: 
        print('Raw TOA not detected! Now use the raw TOA to calculate the flux.')
    for i,pulsefile in enumerate(pulse_list):
        xaxis = pulsefile[:,0]#* tsamp * 1000 * Tdownsamp - 100     #Time
        intensity = pulsefile[:,1]
        data_pulse_TF = data_downsamp[xaxis.astype(int),:]
        #data_pulse_TF_err = data
        # identify the bandwidth
        mu, sigma = pulse.BW_gauss[i][0]
        freq_low_gauss_index = np.abs(freq_fullband - (mu - pctl * sigma)).argmin()
        freq_upp_gauss_index = np.abs(freq_fullband - (mu + pctl * sigma)).argmin()
        
        freq_low_cdf,freq_upp_cdf = pulse.BW_cdf[i][0]
        freq_low_cdf_index = np.abs(freq_fullband - freq_low_cdf).argmin()
        freq_upp_cdf_index = np.abs(freq_fullband - freq_upp_cdf).argmin()
        #if mode == 'avg': waiting for updates (maybe never come)
        CALlist_g.append(get_flux(data_pulse_TF,freq_low_gauss_index,freq_upp_gauss_index,pulse.baseline_data,baseline,std_baseline, SEFD, SEFD_err,data_downsamp))
        CALlist_c.append(get_flux(data_pulse_TF,freq_low_cdf_index,freq_upp_cdf_index,pulse.baseline_data,baseline,std_baseline, SEFD, SEFD_err,data_downsamp))

    pulse.CAL_gauss = CALlist_g
    pulse.CAL_cdf = CALlist_c


# Extreme case: burst discovered in Noise Diode injection
def time_delay(dm, lower_freq=1000.0, upper_freq=1500.0):
    """
    计算特定 DM 下，高频与低频之间的色散延迟。
    
    参数:
    dm: 色散量 (pc cm^-3)
    lower_freq: 较低的频率 (MHz)
    upper_freq: 较高的频率 (MHz)
    
    返回:
    delay: 时间延迟 (单位: 秒)
    """
    # 按照用户提供的 4148808.0 常数公式计算并转换为秒
    delay = 4148808.0 * dm * (1 / lower_freq**2 - 1 / upper_freq**2) / 1000.0
    return delay

def get_contaminated_period_mask(toa_high, dm, f_high, f_low, dt=49.152e-6, period_bins=4096):
    """
    计算受 FRB 污染的噪声管周期区间，确保切除后剩余数据仍为整数个周期。
    
    参数:
    toa_high: 脉冲在最高频 (f_high) 到达的时间 (秒，相对于数据起始时间 T0)
    dm: 色散量 (pc cm^-3)
    f_high: 频带最高频率 (MHz)
    f_low: 频带最低频率 (MHz)
    dt: 原始数据采样分辨率 (秒，例如 49.152e-6)
    period_bins: 噪声管一个完整周期的采样点数 (例如 4096，即 2048 ON + 2048 OFF)
    
    返回:
    sample_range: 元组 (idx_0, idx_1)，表示原始数组中需要切除的样点区间索引
    period_info: 字典，包含受影响的周期编号和详细计算信息
    """
    # 1. 调用独立定义的色散延迟函数获取跨带延迟
    delay_s = time_delay(dm, lower_freq=f_low, upper_freq=f_high)
    logging.info(f'Dispersion delay: {delay_s:.4f} s.')
    # 2. 确定脉冲在原始时间轴上的覆盖范围
    # t_start 为脉冲在最高频进入的时间，t_end 为到达最低频的时间
    t_start = toa_high
    t_end = toa_high + delay_s
    
    # 3. 转换为样点索引 (使用 round 减小浮点误差)
    n_start = round(t_start / dt)
    n_end = round(t_end / dt)
    
    # 4. 周期级拓宽判定：只要周期内有污染，则整周期切除
    # 计算受影响的第一个周期起始索引和最后一个周期的结束索引
    p_start = n_start // period_bins  # 向下取整到周期起点
    p_end = np.ceil(n_end / period_bins)  # 向上取整到周期终点
    
    # 5. 计算最终的样点切片边界
    idx_0 = p_start * period_bins
    idx_1 = p_end * period_bins
    
    sample_range = (int(idx_0), int(idx_1))
    period_info = {
        "start_period": int(p_start),
        "end_period": int(p_end),
        "num_periods_removed": int(p_end - p_start),
        "delay_s": delay_s
    }
    
    return sample_range, period_info

def get_noise_phase_OnPulse(pulse, freq_upp=1500, period_bins=4096, on_bins=2048, Noise=60):
    """
    使用网格化运算计算消色散切片中每个像素对应的噪声管相位，并限制注入时长。
    
    参数:
    pulse      : Pulse 实例，包含 dm, toa, tsamp 等属性
    freq_upp   : 观测频带参考最高频率 (MHz)
    period_bins: 噪声管总周期样点数
    on_bins    : 噪声管 ON 相位的样点数
    Noise      : 噪声管注入的总时长 (秒)，默认为 60s
    """
    # 获取频率轴和相对时间轴
    freq, bandpass, width, profile = pulse.get_profile()

    # 1. 计算各频率的色散延迟 (单位: 秒)
    def _internal_delay(f, f_ref, dm_val):
        return 4148808.0 * dm_val * (1 / f**2 - 1 / f_ref**2)

    delay_vec = _internal_delay(freq, freq_upp, pulse.DM)

    # 2. 创建时频网格
    # T_grid: 相对时间 (s), D_grid: 色散延迟 (s)
    T_grid, D_grid = np.meshgrid(width, delay_vec, indexing='ij')

    # 3. 计算每个像素点相对于观测起始的时间 (t_relative)
    # 注意：pulse.toa 是脉冲到达的绝对时间，我们需要的是相对于观测开始的时间
    # 假设 width 轴已经是相对于观测开始的偏移，或者包含在 t_obs 中
    t_relative_grid = (T_grid + D_grid) / 1e3  # 转换为秒

    # 4. 计算绝对观测时间用于相位判定
    t_obs_grid = ((int(pulse.filenum) - 1) * pulse.obsinfo['Tfile'] + pulse.toa) + t_relative_grid

    # 5. 转换为采样点索引并计算 ON/OFF 状态
    sample_idx_grid = np.round(t_obs_grid / pulse.tsamp).astype(int)
    phase_offset = sample_idx_grid % period_bins
    is_on_phase = phase_offset < on_bins

    # 6. 【新增判断】噪声管注入时长限制
    # 只有在 Noise 时长范围内的时间点才可能为 True
    duration_mask = t_obs_grid <= Noise
    is_on = is_on_phase & duration_mask
    
    logger.info(f"Generated noise phase grid with Noise limit ({Noise}s). Shape: {is_on.shape}")
    
    return is_on

#USUALLY used in cal_ND, not Bandwidth
def downsamp_bkg_bool(is_on, Tdownsamp, Fdownsamp):
    """
    Downsample the boolean mask.
    Logic: In each downsample window, if there is any True (ON), the result is True.
    """
    nt, nf = is_on.shape
    new_nt = nt // Tdownsamp
    new_nf = nf // Fdownsamp
    
    # 1. Regular the shape of the mask to be divisible by downsample factors (No loss in principle)

    is_on_truncated = is_on[:new_nt * Tdownsamp, :new_nf * Fdownsamp]
    
    # 2. Key: .any() in boolean mask is equivalent to logical OR in each downsample window
    is_on_ds = is_on_truncated.reshape(
        new_nt, Tdownsamp, 
        new_nf, Fdownsamp
    ).any(axis=(1, 3))
    logger.info(f"Boolean matrix is downsampled to stay aligned with the burst slice in calibration.")
    return is_on_ds

def get_noise_background(data_noise_folded_masked, is_on, Noise_phase=2048):
    """
    Designed for mitigate the di-dispersed noise background.
    In principle, it can be used as a background module for cal_ND_OffOnly(). But it is not used in this code.

    Input:
    - data_noise_folded_masked: Folded (averaged) noise diode Data
    - is_on: On-Off bool matrix (same shape with burst slice)
    - Noise_phase: Number of subints to use for background calculation (2048 is the default phase in 0.2s-Noise Diode)
    """

    def cut_badpix(Tcal):
        '''
        screen the bad pixels in the Tcal array.
        The bad pixel is *USUALLY* the first time sampling point.
        '''
        masked = np.ma.masked_array(Tcal)
        masked[0, :] = np.ma.masked #
        return masked

    ON_phase_downsamp = cut_badpix(data_noise_folded_masked[:Noise_phase,:])
    OFF_phase_downsamp = cut_badpix(data_noise_folded_masked[Noise_phase:,:])
    ON_phase_mean, ON_phase_std = ON_phase_downsamp.mean(axis=0), ON_phase_downsamp.std(axis=0)
    OFF_phase_mean, OFF_phase_std = OFF_phase_downsamp.mean(axis=0), OFF_phase_downsamp.std(axis=0)
    
    ND_bkg = np.where(is_on, ON_phase_mean-OFF_phase_mean, 0)
    #background_template = np.where(is_on, 8.891468, 0)
    
    
    return ND_bkg

#Calibration func. for burst in Noise Diode (support)
def FAST_cal_ND_OffOnly(pulse,data_noise_folded_masked, Tsys_On, Tsys_err_On, Tsys_Off, Tsys_err_Off, 
                    gains, gains_err, is_on_downsamp, low_pctl=0.05, up_pctl=0.95,Noise_phase=2048,mode='all'):
    """
    针对含有噪声管注入的爆发切片进行精确定标。
    内部嵌套 get_flux 逻辑，支持像素级 ON/OFF 切换。
    Input:
    - pulse: Class Object
    - data_noise_folded_masked: Folded (averaged) noise diode Data
    - Tsys_On,Tsys_err_On; Tsys_Off, Tsys_err_Off
    - gains, gains_err
    - is_on_downsamp: On-Off bool matrix (Nt/Tdownsamp, Nf/Fdownsamp)
    - low_pctl,up_pctl: to calculate the efficient Spectral Width (default: 0.05, 0.95)
    - Noise_phase: Number of subints to use for background extraction (2048 is the default phase in 0.2s-Noise Diode)
    - mode: 校准模式，'all' 或 'offonly'
    """
    # --- 1. data preparation ---
    data_downsamp = pulse.downsamp_data() # (Nt, Nf)
    freq_fullband, bandpass, width, profile = pulse.downsamp_bpprof()
    Tsys_On = Tsys_On.reshape(Tsys_On.shape[0]//pulse.Fdownsamp,pulse.Fdownsamp).mean(axis=1)
    Tsys_err_On = Tsys_err_On.reshape(Tsys_err_On.shape[0]//pulse.Fdownsamp,pulse.Fdownsamp).mean(axis=1)
    Tsys_Off = Tsys_Off.reshape(Tsys_Off.shape[0]//pulse.Fdownsamp,pulse.Fdownsamp).mean(axis=1)
    Tsys_err_Off = Tsys_err_Off.reshape(Tsys_err_Off.shape[0]//pulse.Fdownsamp,pulse.Fdownsamp).mean(axis=1)

    nearest_freq, gain, gain_err = get_nearest_gain(freq_fullband, gains, gains_err) 
    
    # SEFD = Tsys / Gain
    SEFD_On = Tsys_On / gain
    SEFD_Off = Tsys_Off / gain  
    SEFD_err_On = SEFD_On * np.sqrt((1/gain)**2 * Tsys_err_On**2 + (Tsys_On/gain**2)**2 * gain_err**2)
    SEFD_err_Off = SEFD_Off * np.sqrt((1/gain)**2 * Tsys_err_Off**2 + (Tsys_Off/gain**2)**2 * gain_err**2)

    def cut_badpix(Tcal):
        '''
        A toy function. 
        screen the bad pixels in the Tcal array.
        The bad pixel is *USUALLY* the first time sampling point.
        '''
        masked = np.ma.masked_array(Tcal)
        masked[0, :] = np.ma.masked #
        return masked

    # Get the baseline of ON and OFF phase
    ON_phase_downsamp = cut_badpix(data_noise_folded_masked[:Noise_phase,:]).reshape(Noise_phase,len(freq_fullband),pulse.Fdownsamp).mean(axis=2)
    OFF_phase_downsamp = cut_badpix(data_noise_folded_masked[Noise_phase:,:]).reshape(Noise_phase,len(freq_fullband),pulse.Fdownsamp).mean(axis=2)
    ON_phase_mean, ON_phase_std = ON_phase_downsamp.mean(axis=0), ON_phase_downsamp.std(axis=0)
    OFF_phase_mean, OFF_phase_std = OFF_phase_downsamp.mean(axis=0), OFF_phase_downsamp.std(axis=0)
    

    # --- 2. Form 2-D (time-frequency) sampling maps using **is_on_downsamp** bool matrix ---
    baseline_map = np.where(is_on_downsamp, ON_phase_mean, OFF_phase_mean)
    std_base_map = np.where(is_on_downsamp, ON_phase_std, OFF_phase_std)
    SEFD_map = np.where(is_on_downsamp, SEFD_On, SEFD_Off)
    SEFD_err_map = np.where(is_on_downsamp, SEFD_err_On, SEFD_err_Off)
    logger.info('2D baseline and SEFD maps formed.')
    # --- 3. built-in flux calculation function ---
    def get_flux_ND(data_pulse_TF, f_low_idx, f_upp_idx,  
                    bkg_block, std_bkg_block, SEFD_block, SEFD_err_block,mode='all'):
        """
        Major function designed for different Spectral Width.
        **BLOCK**: ON-pulse region
        """
        # Core formula: Flux = ((Data - Base) / Base) * SEFD
        #plt.plot(np.ma.masked_invalid(((data_pulse_TF - bkg_block) / bkg_block) * SEFD_block).mean(axis=1))
        with np.errstate(divide='ignore', invalid='ignore'): #Do not raise warning
            flux_BW = np.ma.masked_invalid(((data_pulse_TF - bkg_block) / bkg_block) * SEFD_block)[:, f_low_idx : f_upp_idx + 1]
            flux_err_BW = np.abs(flux_BW) * np.sqrt(
            (std_bkg_block[:, f_low_idx : f_upp_idx + 1] / data_pulse_TF[:, f_low_idx : f_upp_idx + 1])**2 +
            (std_bkg_block[:, f_low_idx : f_upp_idx + 1] / bkg_block[:, f_low_idx : f_upp_idx + 1])**2 +
            (SEFD_err_block[:, f_low_idx : f_upp_idx + 1] / SEFD_block[:, f_low_idx : f_upp_idx + 1])**2
        ) #relative err propagation
            std_bkg_cal = np.ma.masked_invalid((std_bkg_block/bkg_block) * SEFD_block)[:, f_low_idx : f_upp_idx + 1]
        #mask
        if mode != 'all':
            nchan_BW = flux_BW.mean(axis=0).shape
            nchan_BW_OffOnly = flux_BW.mean(axis=0).count()
            scaling_factor = nchan_BW / nchan_BW_OffOnly
            print('scaling_factor:',scaling_factor)
        # plt.imshow(is_on_BW,origin='lower')
        
        # one can apply scaling factor to obtain the extrapolated flux
        # however, it is not a reasonable attempt under scientific consideration
        peak_BW = flux_BW.max(axis=0)
        area_BW = np.sum(flux_BW, axis=0) #* scaling_factor
        Weff = np.abs(area_BW / peak_BW) 
        area_err = np.sqrt(Weff) * std_bkg_cal #* np.sqrt(scaling_factor)
        
        # flux_err = |flux| * sqrt( (std_base/data)^2 + (std_base/base)^2 + (sefd_err/sefd)^2 )
       
        # fluence
        fluence = area_BW * pulse.tsamp * pulse.Tdownsamp #unit: Jy s
        fluence_err = area_err * pulse.tsamp * pulse.Tdownsamp #unit: Jy s

        # weighted frequency-average of flux density (Not used for now)
        # __Under constrution__
        # weights = 1/flux_err_BW**2
        # weighted_sum = np.sum(flux_BW * weights, axis=1)
        # sum_weights = np.sum(weights, axis=1)
        # flux = weighted_sum / sum_weights # (Nt,)
        # flux_err = 1/np.sqrt(sum_weights)

        flux = flux_BW.mean(axis=1)
        flux_err = flux_err_BW.mean(axis=1)
        # SNR
        SNRp = (peak_BW / std_bkg_cal.mean(axis=0)).mean()
        SNRf = (area_BW / std_bkg_cal.mean(axis=0)).mean()
        
        precision = len(str(pulse.tsamp*pulse.Tdownsamp*1e3).split('.')[1])
        Weff = round(Weff.mean() * pulse.Tdownsamp * pulse.tsamp * 1000,precision) #Unit: ms
        #Weff_err = np.sqrt((area_err/peak_BW)**2 + (Weff / std**2)**2) * pulse.Tdownsamp * pulse.tsamp * 1000 #Unit: ms
        return flux, flux_err, fluence, fluence_err, SNRp, SNRf,Weff#,Weff_err

    # --- 4. loop over all pulses (bursts) ---
    fit_params, pulse_list, _, _, _, _ = pulse.split_toas
    CALlist_g = []
    CALlist_c = []

    pctl = np.sqrt(2 * np.log(1 / abs(1 - (up_pctl - low_pctl))))
    for i, pulse_indices in enumerate(pulse_list):
        xaxis = pulse_indices[:, 0].astype(int) # On-pulse window
        
        # Spectral Width
        mu, sigma = pulse.BW_gauss[i][0]
        freq_low_gauss_index = np.abs(freq_fullband - (mu - pctl * sigma)).argmin()
        freq_upp_gauss_index = np.abs(freq_fullband - (mu + pctl * sigma)).argmin()
        BW_gauss = 2 * pctl * sigma
        mu_err,sigma_err = pulse.BW_gauss[i][1]
        LowFreq_err_gauss = np.sqrt(mu_err**2 + (pctl * sigma_err)**2)
        UppFreq_err_gauss = np.sqrt(mu_err**2 + (pctl * sigma_err)**2)
        BW_err_gauss = (min(mu + pctl * sigma + UppFreq_err_gauss, freq_fullband[-1]) - max(mu - pctl * sigma - LowFreq_err_gauss, freq_fullband[0])) - BW_gauss

        freq_low_cdf,freq_upp_cdf = pulse.BW_cdf[i][0]
        freq_low_cdf_index = np.abs(freq_fullband - freq_low_cdf).argmin()
        freq_upp_cdf_index = np.abs(freq_fullband - freq_upp_cdf).argmin()
        LowFreq_cdf_err, UppFreq_cdf_err = pulse.BW_cdf[i][1]
        BW_cdf = freq_upp_cdf - freq_low_cdf
        BW_err_cdf = (min(freq_upp_cdf + UppFreq_cdf_err, freq_fullband[-1]) - max(freq_low_cdf - LowFreq_cdf_err, freq_fullband[0])) - BW_cdf

        # Extract the data block for the current pulse
        is_on_pulse = is_on_downsamp[xaxis, :]
        data_pulse_TF = data_downsamp[xaxis, :]
        if mode == 'all':
            bkg_block = baseline_map[xaxis, :]
            std_bkg_block = std_base_map[xaxis, :]
            SEFD_block = SEFD_map[xaxis, :]
            SEFD_err_block = SEFD_err_map[xaxis, :]
        else: 
            logger.info("Off-Only calibration mode selected.")
            is_on_pulse_OffOnly = np.broadcast_to(is_on_pulse.any(axis=0),is_on_pulse.shape) # *Key Step*: simplify the intra-pulse ON-OFF bool map
            bkg_block = np.ma.masked_array(baseline_map[xaxis, :],mask = is_on_pulse_OffOnly)
            std_bkg_block = np.ma.masked_array(std_base_map[xaxis, :],mask = is_on_pulse_OffOnly)
            SEFD_block = np.ma.masked_array(SEFD_map[xaxis, :],mask = is_on_pulse_OffOnly)
            SEFD_err_block = np.ma.masked_array(SEFD_err_map[xaxis, :],mask = is_on_pulse_OffOnly)


        # add the Bandwidth uncertainty to fluence error.
        CALresult_G = list(get_flux_ND(data_pulse_TF, freq_low_gauss_index, freq_upp_gauss_index, bkg_block, std_bkg_block, SEFD_block, SEFD_err_block))
        #CALresult_G[3] = np.sqrt(CALresult_G[3]**2 + (CALresult_G[2]*BW_err_gauss/BW_gauss)**2)
        CALresult_C = list(get_flux_ND(data_pulse_TF, freq_low_cdf_index, freq_upp_cdf_index, bkg_block, std_bkg_block, SEFD_block, SEFD_err_block))
        #CALresult_C[3] = np.sqrt(CALresult_C[3].mean()**2 + (CALresult_C[2].mean()*BW_err_cdf/BW_cdf)**2)
        #print(CALresult_C[3].mean())
        CALlist_g.append(CALresult_G)
        CALlist_c.append(CALresult_C)
    
    # pulse.CAL_gauss = CALlist_g
    # pulse.CAL_cdf = CALlist_c
    if mode != 'all':
        logger.info("2D calibration with Noise Diode (Off-Only) completed.")
    else:
        logger.info("2D calibration with Noise Diode completed.")

    pulse.CAL_gauss = CALlist_g
    pulse.CAL_cdf = CALlist_c

'''

'''
def get_CALdata(self):
    """
    as is named
    """
    # 1. 提取初始数据
    freq, bandpass, width, profile = self.downsamp_bpprof()
    # split_toas = self.split_toas # 在方法内部直接使用 self.split_toas
    # BW_note = self.BW_note     # 在方法内部直接使用 self.BW_note

    all_data = [] # 用于存储每个 Note_bp 循环的结果，虽然您的原代码只生成了一个 data 列表
                # 但是因为循环体结束于 data 赋值，所以假设您希望对每个 Note_bp 生成一个数据项
                # 如果您只想要最后一个 data，则不需要这个列表。
                # 根据您的代码结构，我将返回循环中生成的最后一个 data 列表。
    CALlist_G = self.CAL_gauss
    CALlist_C = self.CAL_cdf
    for i, Note_bp in enumerate(self.BW_note):
        
        CALdata_G = CALlist_G[i]
        CALdata_C = CALlist_C[i]
        # --- load initial parameters ---
        fit_params, pulse_list, burstnum, BurstLabel, snr_peak_list, snr_burst_list = self.split_toas
        
        # Assuming that split_toas consists of (fit_params, pulse_list, burstnum, BurstLabel, snr_peak, snr_burst)
        pulse_width_list = self.pulse_width_list
        pulse_width, pulse_width_err = np.array(pulse_width_list[i]) * self.tsamp * self.Tdownsamp  * 1e3
        prof_i = pulse_list[i]
        xaxis = prof_i[:, 0]
        intensity = prof_i[:, 1]
        peak_toa_idx = np.argwhere(intensity == intensity.max())[0][0]
        split_toa = width[xaxis.astype(int)][peak_toa_idx] / 1000 + self.toa
        Note_prof = BurstLabel[i]
        snr_peak = snr_peak_list[i]
        snr_burst = snr_burst_list[i]

        # --- Spectral parameters ---
        BW_gauss_data, BW_err_gauss_data = self.BW_gauss[i]
        mu, sigma = BW_gauss_data
        mu_err, sigma_err = BW_err_gauss_data
        # W90 of Gaussian
        Weff = np.sqrt(2 * np.log(10)) 
        LowFreq_gauss = mu - Weff * sigma
        UppFreq_gauss = mu + Weff * sigma
        LowFreq_err_gauss = np.sqrt(mu_err**2 + (Weff * sigma_err)**2)
        UppFreq_err_gauss = np.sqrt(mu_err**2 + (Weff * sigma_err)**2)
        BW_gauss = UppFreq_gauss - LowFreq_gauss
        BW_err_gauss = np.sqrt(LowFreq_err_gauss**2 + UppFreq_err_gauss**2) 
        Weff_gauss = CALdata_G[-1]         #differ from SPanalysis         
        SNR_int_gaussian = self.SNRint_list[i][0]    
        # CDF
        BW_cdf_data, BW_err_cdf_data = self.BW_cdf[i]
        LowFreq_cdf, UppFreq_cdf = BW_cdf_data
        LowFreq_cdf_err, UppFreq_cdf_err = BW_err_cdf_data
        BW_cdf = UppFreq_cdf - LowFreq_cdf
        BW_err_cdf = np.sqrt(LowFreq_cdf_err**2 + UppFreq_cdf_err**2)
        Weff_cdf = CALdata_C[-1]         #differ from SPanalysis         
        SNR_int_cdf = self.SNRint_list[i][1]
            
        # --- Calibration results ---
        # flux (unit: mJy)
        # fluence (unit: mJy ms)
        flux_gauss, flux_err_gauss = CALdata_G[0][peak_toa_idx] * 1e3, CALdata_G[1][peak_toa_idx] * 1e3
        fluence_gauss, fluence_err_gauss = CALdata_G[2].mean() * 1e6, CALdata_G[3].mean() * 1e6      
        flux_cdf, flux_err_cdf = CALdata_C[0][peak_toa_idx] * 1e3, CALdata_C[1][peak_toa_idx] * 1e3
        fluence_cdf, fluence_err_cdf = CALdata_C[2].mean() * 1e6, CALdata_C[3].mean() * 1e6    

        # 
        # MJD = SMJD + ( 文件编号 * 采样时间 * 1024 * 子带数 + split_toa ) / 秒到天的转换因子
        if type(self.obsinfo) == dict:
            #.json format
            MJD = self.obsinfo['MJD_start'] + ((int(self.filenum) - 1) * self.obsinfo['Tfile'] + split_toa) / 86400
        else:
            # obs_info.csv maybe
            MJD = self.obsinfo['smjd'] + ((int(self.filenum) - 1) * self.tsamp * 1024 * self.obsinfo['nsub'] + split_toa) / 86400 #Check

        # --- build final data list ---
        data = [
            self.date,
            f'{MJD.item():.11f}',
            self.filenum, 
            f'{self.toa:.4f}', 
            f'{self.DM:.1f}', 
            f'{i+1}', # 脉冲序号
            f'{split_toa:.4f}',
            f'{pulse_width:.2f}', 
            f'{pulse_width_err:.2f}',
            f'{snr_peak:.2f}',
            f'{snr_burst:.2f}',
            # 高斯拟合结果
            f'{mu:.2f}', f'{mu_err:.2f}', 
            f'{sigma:.2f}', f'{sigma_err:.2f}', 
            f'{LowFreq_gauss:.2f}', f'{UppFreq_gauss:.2f}',
            f'{BW_gauss:.2f}',f'{BW_err_gauss:.2f}', # 修正：原代码是 .2f，但没有前导零
            f'{Weff_gauss:.2f}','-', # differ from SPanalysis         
            f'{flux_gauss:.1f}', f'{flux_err_gauss:.1f}',
            f'{fluence_gauss:.1f}',f'{fluence_err_gauss:.1f}', 
            f'{SNR_int_gaussian:.2f}',
            # CDF 结果
            f'{LowFreq_cdf:.2f}', f'{UppFreq_cdf:.2f}', 
            f'{LowFreq_cdf_err:.2f}', f'{UppFreq_cdf_err:.2f}', 
            f'{BW_cdf:.2f}',f'{BW_err_cdf:.2f}', # 修正：原代码是 .2f，但没有前导零
            f'{Weff_cdf:.2f}','-', # differ from SPanalysis         
            f'{flux_cdf:.1f}', f'{flux_err_cdf:.1f}', 
            f'{fluence_cdf:.1f}', f'{fluence_err_cdf:.1f}', 
            f'{SNR_int_cdf:.2f}',
            Note_prof, 
            Note_bp
        ]
        #print(data)
        all_data.append(data)
        # 0,pulse.date,观测日期。
        # 1,f'{MJD.item():.11f}',脉冲到达的修正儒略日（MJD），精度为 11 位小数。
        # 2,pulse.filenum,观测文件的编号。
        # 3,f'{pulse.toa:.4f}',文件的相对 TOA（观测开始时间后的时间），单位为秒，精度为 4 位小数。
        # 4,f'{pulse.DM:.1f}',脉冲的色散量（DM），精度为 1 位小数。
        # 5,f'{i+1}',当前分析的子脉冲或爆发序号（从 1 开始）。
        # 6,f'{split_toa:.4f}',分段（或峰值）的相对 TOA，单位为秒，精度为 4 位小数。
        # 7,f'{pulse_width:.2f}',分段（或峰值）的脉冲宽度，单位为毫秒，精度为 2 位小数。
        # 8,f'{pulse_width_err:.2f}',脉冲宽度的误差，单位为毫秒，精度为 2 位小数。
        # 9,snr_peak,当前脉冲（分段）的峰值信噪比。
        # 10,snr_burst,当前脉冲（分段）的爆发信噪比（积分信噪比）。
        # 11,f'{mu:.2f}',高斯拟合的中心频率 (μ)，单位 MHz，精度 2 位小数。
        # 12,f'{mu_err:.2f}',μ 的误差，单位 MHz，精度 2 位小数。
        # 13,f'{sigma:.2f}',高斯拟合的带宽标准差 (σ)，单位 MHz，精度 2 位小数。
        # 14,f'{sigma_err:.2f}',σ 的误差，单位 MHz，精度 2 位小数。
        # 15,f'{LowFreq_gauss:.2f}',"高斯拟合结果的低频 90% 截止频率（Flow,G​），单位 MHz。"
        # 16,f'{UppFreq_gauss:.2f}',"高斯拟合结果的高频 90% 截止频率（Fup,G​），单位 MHz。"
        # 17,f'{BW_gauss:.2f}',"高斯拟合结果的90% 有效带宽（Fup,G​−Flow,G​），单位 MHz。"
        # 18,f'{BW_err_gauss:.2f}',90% 有效带宽的误差，单位 MHz。
        # 19,f'{Weff_gauss:.2f}',"高斯拟合结果的有效带宽（Fup,G​−Flow,G​），单位 MHz。"
        # 20,f'{Weff_err_gauss:.2f}',有效带宽的误差，单位 MHz。
        # 21,f'{flux_gauss:.1f} mJy',高斯拟合的峰值流量（Flux），单位 mJy，精度 1 位小数。
        # 22,f'{flux_err_gauss:.1f}',峰值流量的误差，单位 mJy。
        # 23,f'{fluence_gauss:.1f}',高斯拟合的总流量（Fluence），单位 Jy ms，精度 1 位小数。
        # 24,f'{fluence_err_gauss:.1f}',总流量的误差，单位 Jy ms。
        # 25,f'{SNR_int_gaussian:.2f}',"高斯拟合结果的积分信噪比（SNR​int,G​）。"
        # 26,f'{LowFreq_cdf:.2f}',"CDF 方法计算的低频 90% 截止频率（Flow,C​），单位 MHz。"
        # *27,f'{UppFreq_cdf:.2f}',"CDF 方法计算的高频 90% 截止频率（Fup,C​），单位 MHz。"
        # *28,f'{LowFreq_cdf_err:.2f}',"Flow,C​ 的误差，单位 MHz。"
        # *29,f'{UppFreq_cdf_err:.2f}',"Fup,C​ 的误差，单位 MHz。"
        # *30,f'{BW_cdf:.2f}',"CDF 方法计算的90% 有效带宽（Fup,C​−Flow,C​），单位 MHz。"
        # *31,f'{BW_err_cdf:.2f}',90% 有效带宽的误差，单位 MHz。
        # *32,f'{Weff_cdf:.2f}',"CDF 方法计算的有效带宽（Fup,C​−Flow,C​），单位 MHz。"
        # *33,f'{Weff_err_cdf:.2f}',有效带宽的误差，单位 MHz。
        # *34,f'{flux_cdf:.1f} mJy',CDF 方法计算的峰值流量（Flux），单位 mJy，精度 1 位小数。
        # *35,f'{flux_err_cdf:.1f}',峰值流量的误差，单位 mJy。
        # *36,f'{fluence_cdf:.1f}',CDF 方法计算的总流量（Fluence），单位 Jy ms，精度 1 位小数。
        # *37,f'{fluence_err_cdf:.1f}',总流量的误差，单位 Jy ms。
        # *38,f'{SNR_int_cdf:.2f}',"CDF 方法计算的积分信噪比（SNR​int,C​）。"
        # 39,Note_prof,脉冲配置文件的标记/注释（例如来自 BurstLabel 或 'Unidentified!'）。
        # *40,Note_bp,窄带分析的标记/注释（来自 pulse.BW_note）。
    
    # 假设至少有一个 Note_bp
    try:
        return all_data
    except UnboundLocalError:
        # 如果 self.BW_note 为空，则 data 未定义
        print('Warning: Bandpass is empty.')
        return [] # 或根据实际需求返回错误或默认值