import numpy as np
from glob import glob
import pandas as pd
import csv
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit
from scipy.optimize import leastsq
from scipy import signal
from scipy.stats import norm
import scipy.ndimage as ndi

#import cmplstyle
from collections import Counter

'''   
Contributor: wjlu
Last edited: 2026.5.10
log:
- 2026.5.10: add specially designed function for Xu22

Basics: 
 - split the bursts by uniformed definition (toa_split)
 - give a quick figure complex (dynspec_extract)
Extended (if you have a published table to pseudo-calibrate the burst; specific to Lu's KSP project):
 - read the published flux & fluence, re-calibrate the burst (cal_BW, flux_recal)
 - Automatically give the re-calibrated burst's figure complex (dynspec_extract)
To be extended:
 - calibration

Input:
 - Burst slice: Time-Frequency de-dispersed dynamic spectra
 -----------------------Example of burst slice--------------------------
 - File name: 20240305_0013_toa4.9764s_subint2_Td1_Fd1_DM528.4_B00108.npy 
    Format: {date}_{str(file_num).zfill(4)}_toa{str(round(toa,4))}s_subint{str(int(sampperbox // samppersubint)*2)}_Td{Tdownsamp}_Fd{Fdownsamp}_DM{str(DM)}_B{burstID.zfill(5)}.npy
 - subint: length of subints (usually 4, some logics about the manual time window for regularity)
 - Td, Fd: Downsampling rate, 1 in defalut for raw data
 - P.S. BurstID can be canceled, but not yet

-----------------------Example of obs_info --------------------------
mjd      DATE          smjd     nsub     Tsamp    time  last_file  last_sub  count   rate  
60374.0  20240305  60374.188194  64.0  0.000098  1800.0    280.0    140.0    237.0   474.0  
what's really matters: smjd,nsub,Tsamp
CAUTION: tsamp * fsamp usually equals to 49.152e-6 * 0.122, except for some abnormal observations (e.g. 20240128 in FRB20240114A) 

-----------------------Example of table (for flux)--------------------------
'{mjd:.11f},{(mjd - mjd_start) * 86400:.4f},{filenum:04d},{toa:.4f},{DM:.1f},{SNRp:.1f},{SNRf:.1f},{Weff:.2f},{LowFreq:.1f},{HighFreq:.1f},{BWerr:.2f},{Flux:.2f},{Fluxerr:.2f},{Fluence:.2f},{Fluenceerr:.2f},{BurstID}'
what's really matters: from SNRp to BurstID

Workflow:
 -* Using {Table_reduc.ipynb} to generate table for flux
 -  Using {SPcut.py} and {table for flux} to get the burst slices
 -  Using {this script} to perfrom data analysis.
'''

   

#General functions
def gauss(x, a, b, c, d):
    return a * np.exp(-(x - b) ** 2 / (2 * c ** 2)) + d

def mean_filter_1d(signal, window_size):
    """
    As is named
    """
    # if window_size % 2 == 0:
    #     raise ValueError("window_size 必须是奇数")
    
    pad_size = window_size // 2
    padded_signal = np.pad(signal, pad_size, mode='reflect')  # 边界填充
    filtered_signal = np.zeros_like(signal)
    
    for i in range(len(signal)):
        window = padded_signal[i:i + window_size]
        filtered_signal[i] = np.mean(window)
    
    return filtered_signal

def find_intersection_indices(line1, line2):
    """
    查找两条线的交点索引（向量化实现）。

    参数：
    - line1: 第一条线的数组数据（NumPy数组或列表）。
    - line2: 第二条线的数组数据（NumPy数组或列表）。

    返回：
    交点的索引列表（满足条件的索引）。
    """
    line1 = np.asarray(line1)
    line2 = np.asarray(line2)
    # 计算相邻点的差值乘积
    product = (line1[:-1] - line2[:-1]) * (line1[1:] - line2[1:])
    # 找到乘积为负的索引（即交点所在的区间）
    indices = np.where(product < 0)[0]
    return indices.tolist()

def smooth(array,snr_burst):
    '''
    Multiple mean filter
    '''
    array /= np.max(array)

    
    filtered_array = mean_filter_1d(array, int(len(array)*0.05))
    if snr_burst < 7:
        filtered_array = mean_filter_1d(filtered_array, int(len(filtered_array)*0.1))
        filtered_array = mean_filter_1d(filtered_array, int(len(filtered_array)*0.1))

    else: 
        filtered_array = mean_filter_1d(filtered_array, int(len(filtered_array)*0.05))
    filtered_array /= filtered_array.max()

    return filtered_array


class Pulse:
    def __init__(self,PATH, pulsename, table,obs_info, datatype='frb'):
        '''
        Read the filename
        '''
        #global obs_info
        font = {
        'family': 'Times New Roman',
        'size': 16}
        self.pulsename = pulsename
        self.PATH = PATH
        filename = PATH + self.pulsename
        self.datatype = datatype
        self.data = np.load(filename)

        self.date = self.pulsename.split('_')[0]
        maskchannel = np.where(self.data.mean(axis=0) == 0)[0] #Important
        self.data = np.ma.masked_array(self.data)
        self.data[:,maskchannel] = np.ma.masked

        if type(obs_info) == dict:
            self.obsinfo = obs_info
        else:
            # specific to Statistics
            self.obsinfo = obs_info[obs_info['date'] == int(self.date)]
        self.filenum = self.pulsename.split('_')[1]
        self.toa = float(self.pulsename.split('_toa')[1].split('s')[0])
        self.Td = int(self.pulsename.split('_Td')[1].split('_')[0])
        self.Fd = int(self.pulsename.split('_Fd')[1].split('_')[0])
        self.DM = float(self.pulsename.split('_DM')[1].split('_B')[0])
        self.BurstID =float(self.pulsename.split('_B')[1].split('.npy')[0])
        self.get_SampRate()
        # if self.tsamp > 49.152e-6:
        #     self.data = self.data[1024:2048,:]
        #manual correction
        '''
        For whose toa is at the very edge of subint
        '''
        freq,bandpass,width,profile = self.get_profile()
        self.toa -= 4148808.0 * self.DM * (1. / (freq[-1]) ** 2 - 1. / (1500) ** 2) / 1000.  #very tiny correction
        
        
        #self.get_PubFlux(table)
        if not hasattr(self,'Weff'):
            self.Weff = 2 #Unit: ms
        self.toa_split()

        
    def get_SampRate(self,tsamp_def=49.152e-6,fsamp_def=0.1220703125,Tdownsamp=8,Fdownsamp=8):
        '''
        Get the sample and downsampling rate from raw data to the pulse.
        Aim: Especially for those pulses with different sample rate (i.e. 8k sampling or ...).
        '''
        self.tsamp = self.obsinfo['Tsamp'].values[0] * self.Td #which assumes that only one time resolution in a single day
        self.fsamp = fsamp_def 
        

        self.Tdownsamp = int(tsamp_def * Tdownsamp // self.tsamp)
        self.Tdownsamp = Tdownsamp
        self.Fdownsamp = Fdownsamp

        samppersubint = 1024#
        box = int(float(self.pulsename.split('_subint')[1].split('_Td')[0]))
        #self.box = np.ceil(int(box/1000/self.tsamp)/samppersubint) * samppersubint * self.tsamp * 1000
        self.box = box//2 * samppersubint * self.tsamp * 1000

    def get_profile(self):
        '''
        Get the raw bandpass & profile
        '''
        bandpass = np.where(np.sum(self.data, axis=0) == 0, np.nan, np.sum(self.data, axis=0))
        freq = 1000 + np.arange(len(bandpass)) * self.fsamp
        profile = np.sum(self.data, axis=1)
        width = np.arange(len(profile)) * self.tsamp * 1e3 - self.box #self.box
        width = np.arange(len(profile)) * self.tsamp * 1e3 - (int(self.box / 1e3 / self.tsamp) * self.tsamp + self.toa % (self.tsamp * 1024)) * 1e3 #+ 1024*self.tsamp * 1e3
        # if self.tsamp > 49.152e-6:
        #     width = np.arange(len(profile)) * self.tsamp * 1e3 - (int(self.box / 1e3 / self.tsamp) * self.tsamp + self.toa % (self.tsamp * 1024)) * 1e3 + 1024*self.tsamp * 1e3
        
        return freq,bandpass,width,profile
    
    def Mask_manual(self, mask):
        # Do it when:
        # 1. The pulse is discovered during the noise diode injection. Mask is from the stacked ND dynamic spectrum.
        # 2. TBD
        data = np.ma.masked_array(self.data)
        data[:,mask] = np.ma.masked
        self.data = data
    
    def downsamp_bpprof(self,Tdownsamp=8,Fdownsamp=8):
        '''
        Downsamp the very original pusle if needed.
        input:
        Tdownsamp: targeted downsampling factor in time
        Fdownsamp: targeted downsampling factor in frequency
        return: 
        downsampled profile, width, bandpass, and frequency
        '''


        # tsamp_def=49.152e-6
        # fsamp_def=0.1220703125
        freq,bandpass,width,profile = self.get_profile()
        # self.Tdownsamp = int(Tdownsamp // int(self.obsinfo['Tsamp'].values[0]/tsamp_def))
        # self.Fdownsamp = Fdownsamp * int(self.obsinfo['Tsamp'].values[0]/tsamp_def)
        if int(self.date) == 20240128: # 240114A special
            self.Tdownsamp = 2
            self.Fdownsamp = 8
        downsampled_prof   = profile.reshape(len(profile)//self.Tdownsamp,self.Tdownsamp).sum(axis=1)
        downsampled_width  = width.reshape(len(width)//self.Tdownsamp,self.Tdownsamp).mean(axis=1)
        downsampled_bp     = bandpass.reshape(len(bandpass)//self.Fdownsamp,self.Fdownsamp).sum(axis=1) #this is not robust
        downsampled_freq   = freq.reshape(len(freq)//self.Fdownsamp,self.Fdownsamp).mean(axis=1)

        return downsampled_freq,downsampled_bp,downsampled_width,downsampled_prof

    def downsamp_data(self):
        
        l,w = self.data.shape
        data_downsamp = self.data.reshape(int(l/self.Tdownsamp),self.Tdownsamp,int(w/self.Fdownsamp),self.Fdownsamp).mean(axis=(1,3))
        return data_downsamp
        
    def find_peaks_bpprof(self,array,mean,std):
        '''
        find peaks as named
        '''
        try: 
            # prior from personal choice
            peaks = signal.find_peaks(array,height=mean+7*std,width=[1,int(len(array)/4)],prominence=(std,1))
            #peaks = signal.find_peaks(array,height=np.min(array)+7*std,width=[1,int(len(array)/4)],prominence=(std,np.max(array)))
            lpeaks = peaks[0].shape[0]
            nppeaks = np.zeros([4, lpeaks])
            nppeaks[0, :] =  np.array(peaks[0])
            nppeaks[1, :] =  np.array(peaks[1]['left_ips'])
            nppeaks[2, :] =  np.array(peaks[1]['right_ips'])
            nppeaks[3, :] =  np.array(peaks[1]['peak_heights']) + mean
            nppeaks = nppeaks.T[np.lexsort(-nppeaks)].T
            #print('Number of significant peaks:',len(nppeaks[0]))
        except Exception as err:
            print(err)
            print('No significant peaks found!')

            return 'Unidentified!'

        return nppeaks

    def get_PubFlux(self, table):
        '''
        Read the flux from published table and get the Scaling Factor
        '''
        PubTable = np.loadtxt(table,delimiter=',',ndmin=2)
        BurstInfo = PubTable[PubTable[:,-1] == self.BurstID]
        self.MJD = BurstInfo[:,0].item()
        self.SNRp = BurstInfo[:,5].item()
        self.SNRf = BurstInfo[:,6].item()
        self.Weff = BurstInfo[:,7].item() 
        self.FreqRange = BurstInfo[:,8].item(),BurstInfo[:,9].item()
        self.BWerr = BurstInfo[:,10].item()
        self.flux = BurstInfo[:,11].item()# * 1000
        self.flux_err = BurstInfo[:,12].item()# * 1000 #unit: mJy
        self.fluence = BurstInfo[:,13].item()# * 1000

        
        # data_downsamp = data_downsamp - np.mean(data_downsamp,axis=0).transpose().astype(np.float64)
        freq,_,width,_ = self.downsamp_bpprof()
        data_downsamp = self.downsamp_data()

        box = 10#self.Weff  #(unit:ms), also the backup time window
        box_int = np.ceil(box /(self.tsamp * self.Tdownsamp) / 1000).astype(int)
        toa_int = np.argmin(abs(width))
        burst_Tstart = toa_int-box_int
        burst_Tend = toa_int+box_int
        lowFreq = max(self.FreqRange[0],freq[0])
        uppFreq = min(self.FreqRange[1],freq[-1])
        burst_Fstart = np.argmin(abs(freq - lowFreq))
        burst_Fend = np.argmin(abs(freq - uppFreq))
        
        pulse_calibrated = data_downsamp[burst_Tstart:burst_Tend,burst_Fstart:burst_Fend].sum(axis=1)
        prof_calibrated = data_downsamp[:,burst_Fstart:burst_Fend].sum(axis=1)
        mean,std,_ = self.find_coldsky(prof_calibrated)# prof, not pulse
        pulse_calibrated -= mean
        peak_calibrated = max(pulse_calibrated)
        Scaling_Factor = self.flux * (uppFreq - lowFreq) / peak_calibrated
        SF_err = np.sqrt((self.flux_err * (uppFreq - lowFreq) / peak_calibrated)**2 + (self.BWerr * self.flux / peak_calibrated)**2 + (self.flux * (uppFreq - lowFreq) / peak_calibrated**2 * std)**2)
        SF_err = np.sqrt((self.flux_err * (uppFreq - lowFreq) / peak_calibrated)**2 + (self.flux * (uppFreq - lowFreq) / peak_calibrated**2 * std)**2) #Special for 220912: No BWerr
        #print(max(Burst_calibrated.sum(axis=1)),burst_Fstart,burst_Fend)


        #print(max(Burst_calibrated.sum(axis=1)),burst_Fstart,burst_Fend)
        self.flux_scaling = Scaling_Factor
        self.SFerr = SF_err

    def get_PubFlux_fullband(self, table):
        '''
        Read the flux from published table and get the Scaling Factor
        Special designed for FRB 20201124A:
            - Epoch 1 (Xu et al. 2022): flux in Jy & fluence in Jy ms
            - Epoch 2 (Zhang et al. 2022): flux in mJy & fluence in Jy ms; Fullband
        FRB 20220912A:
            - Epoch 1 (Xu et al. 2022): flux in Jy & fluence in Jy ms
            - Epoch 2 (Zhang et al. 2022): flux in mJy & fluence in Jy ms; Fullband
        '''
        PubTable = np.loadtxt(table,delimiter=',',ndmin=2)
        BurstInfo = PubTable[PubTable[:,-1] == self.BurstID]
        self.SNRp = BurstInfo[:,5].item()
        self.SNRf = BurstInfo[:,6].item()
        self.Weff = BurstInfo[:,7].item() 
        #self.EpochNum = BurstInfo[:,8].item(),BurstInfo[:,9].item()
        lowFreq, uppFreq = BurstInfo[:,8].item(),BurstInfo[:,9].item()
        # burst_Fstart = np.argmin(abs(freq - lowFreq))
        # burst_Fend = np.argmin(abs(freq - uppFreq))
        self.Bandwidth = BurstInfo[:,10].item()
        self.flux = BurstInfo[:,11].item()
        self.flux_err = BurstInfo[:,12].item()
        self.fluence = BurstInfo[:,13].item()*1000

        
        # data_downsamp = data_downsamp - np.mean(data_downsamp,axis=0).transpose().astype(np.float64)
        freq,_,width,_ = self.downsamp_bpprof()
        data_downsamp = self.downsamp_data()
        baseline = np.mean(self.baseline_data,axis=0).transpose().astype(np.float64)
        
        box = self.Weff  #(unit:ms), also the backup time window
        box_int = np.ceil(box /(self.tsamp * self.Tdownsamp) / 1000).astype(int)
        toa_int = np.argmin(abs(width))
        burst_Tstart = toa_int-box_int
        burst_Tend = toa_int+box_int
        
        bandpass_split = (data_downsamp-baseline)[burst_Tstart:burst_Tend,:].mean(axis=0)
        peak_calibrated = freq[np.argmax(bandpass_split/np.std(self.baseline_data,axis=0))]
        self.peakFreq = peak_calibrated # Xu22 only provides the bandwidth instead of the spectral range
        lowFreq = max(peak_calibrated-self.Bandwidth/2,freq[0])
        uppFreq = min(peak_calibrated+self.Bandwidth/2,freq[-1])
        burst_Fstart = np.argmin(abs(freq - lowFreq))
        burst_Fend = np.argmin(abs(freq - uppFreq))
        
        # pulse_calibrated = data_downsamp[burst_Tstart:burst_Tend,burst_Fstart:burst_Fend].sum(axis=1)
        # prof_calibrated = data_downsamp[:,burst_Fstart:burst_Fend].sum(axis=1)
        #Epoch 2
        pulse_calibrated = data_downsamp[burst_Tstart:burst_Tend,:].sum(axis=1)
        prof_calibrated = data_downsamp.sum(axis=1)

        mean,std,_ = self.find_coldsky(prof_calibrated)# prof, not pulse
        pulse_calibrated -= mean
        peak_calibrated = max(pulse_calibrated)
        Scaling_Factor = self.flux * (uppFreq - lowFreq) / peak_calibrated
        SF_err = np.sqrt((self.flux_err * (uppFreq - lowFreq) / peak_calibrated)**2 + (self.flux * (uppFreq - lowFreq) / peak_calibrated**2 * std)**2)
        #print(max(Burst_calibrated.sum(axis=1)),burst_Fstart,burst_Fend)


        #print(max(Burst_calibrated.sum(axis=1)),burst_Fstart,burst_Fend)
        self.flux_scaling = Scaling_Factor
        self.SFerr = SF_err


    def toa_split(self):
        '''
        Split the initial pulse into (several) pulse(s) by Gaussian and definition.
        '''

        freq,bandpass,width,profile = self.downsamp_bpprof() # downsampled data
        #Normalization
        Prof_baseline = np.min(profile)
        profile -= Prof_baseline
        Prof_max = np.max(profile)
        profile /= Prof_max
        
        mean_prof,std_prof,flag_std = self.find_coldsky(profile)#find cold sky

        section = np.arange(len(profile))
        # print(len(profile))
        section_plot = np.linspace(0,len(profile),2000)

        nppeaks = self.find_peaks_bpprof(profile,mean_prof,std_prof)

        flag_rawtoa = 0
        toa_int = np.argmin(abs(width))
        if type(nppeaks) != str and np.shape(nppeaks)[1] !=0:
            print('Number of significant peaks:',len(nppeaks[0]))
            fit_params = []
            fit_params_err = []
            for i in range(len(nppeaks[0])):
                info = nppeaks[:,i]
                width_signal  = info[2] - info[1]
                peak = info[3]# * Prof_max + Prof_baseline
                bound=([peak-3*std_prof,info[1]-0.5*width_signal,0,-5*std_prof], [peak+3*std_prof,info[2]+0.5*width_signal,width_signal,5*std_prof])
                popt,pcov =  curve_fit(gauss,section,profile,bounds=bound,maxfev=10000)
                a,b,c,d = popt
                #if b + 3*c < len(section):
                fit_params_err.append(np.sqrt(np.diag(pcov)))
                fit_params.append(popt)
            
            sorted_indices = np.argsort(np.array(fit_params)[:, 1])
            fit_params = np.array(fit_params)[sorted_indices]
            fit_params_err = np.array(fit_params_err)[sorted_indices]
            # print(fit_params)
            # print(fit_params_err)
            #Gaussian component(s)
            profile_fit = np.zeros(len(section_plot))
            for param in fit_params:
                A,mu,sigma,d = param
                profile_fit += gauss(section_plot,A,mu,sigma,0)

            pulse_list = []
            pulse_width_list = []
            BurstLabel = []
            pulsenum = 1
            pulse_name = 'P' + str(pulsenum).zfill(2)
            burstnum = 1
            burst_name = 'B' + str(burstnum).zfill(2)
            ledge = int(fit_params[0][1] - 3 * fit_params[0][2]) 
            ledge_err = fit_params_err[0][1:3]
            hedge = np.ceil(fit_params[0][1] + 3 * fit_params[0][2]) 
            hedge_err = fit_params_err[0][1:3]
            if len(fit_params) > 1:
                valley = np.zeros(len(fit_params) - 1)
                valley_bin = np.zeros(len(fit_params) - 1)
                for ii in range(len(fit_params) - 1):
                 
                    valley[ii] = np.min(profile[int(fit_params[ii][1]):int(fit_params[ii+1][1] + 1)])
                    #valley_bin[ii] = int(fit_params[ii][1]) + np.min(np.where(profile[int(fit_params[ii][1]):int(fit_params[ii+1][1]+1)] == valley[ii])[0])
                
                for i,param in enumerate(fit_params[:-1]):
                    A,mu,sigma,d = param
                    width_fit  = round(abs(2 * 3 * sigma * self.tsamp * self.Tdownsamp * 1e3), 2)
                    central = int(param[1])
                    #Def. 1 (Abandoned)
                    #if valley[i] - Profilemean < 3. * ProfileStd:
                    
                    #Def. 2
                    if profile[central] - valley[i] > 5. * std_prof and (
                            fit_params[i + 1][1] - central) * self.tsamp * self.Tdownsamp * 1e3 > width_fit:
                        print('Divided into two pulses')
                        if pulsenum > 1:
                            BurstLabel.append('C')
                        else:
                            BurstLabel.append('S')
                            pulsenum = 1

                        index = np.array([index for index,j in enumerate(section) if j >= ledge and j <= hedge])
                        time_out = section[index]
                        Profile_out = profile[index] - mean_prof
                        data_out = np.array([time_out,Profile_out])
                        pulse_list.append(data_out.T)
                        pulse_width = hedge - ledge
                        pulse_width_err = np.sqrt(ledge_err[0]**2 + hedge_err[0]**2 + 9 * (ledge_err[1]**2 + hedge_err[1]**2))
                        pulse_width_list.append([pulse_width,pulse_width_err]) # width in pixel

                        if toa_int in time_out:
                            flag_rawtoa += 1
                            # print(flag_rawtoa)
                        
                        ledge = int(fit_params[i+1][1] - 3 * fit_params[i+1][2])
                        ledge_err = fit_params_err[i+1][1:3]
                        hedge = np.ceil(fit_params[i+1][1] + 3 * fit_params[i+1][2])
                        hedge_err = fit_params_err[i+1][1:3]
                        burstnum += 1
                        burst_name = 'B' + str(burstnum) 

                        if i == len(fit_params) - 2:
                            if pulsenum > 1:
                                BurstLabel.append('C') # C for Complex
                            else:
                                BurstLabel.append('S') # S for Single
                            index = np.array([index for index,i in enumerate(section) if i >= ledge and i <= hedge])
                            time_out = section[index]
                            Profile_out = profile[index] - mean_prof
                            data_out = np.array([time_out,Profile_out])
                            pulse_list.append(data_out.T)
                            pulse_width = hedge - ledge
                            pulse_width_err = np.sqrt(ledge_err[0]**2 + hedge_err[0]**2 + 9 * (ledge_err[1]**2 + hedge_err[1]**2))
                            pulse_width_list.append([pulse_width,pulse_width_err]) # width in pixel
                            if toa_int in time_out:
                                flag_rawtoa += 1
                            #np.savetxt(Profilefilename + 'burst' +     str(burst_nub) +    ':' + peakname, Profile)

                    else:
                        #print(ledge,hedge)
                        
                        print('There may be a multi-component!')
                        pulsenum += 1
                        hedge = np.ceil(fit_params[i+1][1] + 3 * fit_params[i+1][2])
                        hedge_err = fit_params_err[i+1][1:3]
                        if i == len(fit_params) - 2:
                            if pulsenum > 1:
                                BurstLabel.append('C')
                            else:
                                BurstLabel.append('S')
                            index = np.array([index for index,i in   enumerate(section) if i <= hedge and i >= ledge])
                            time_out = section[index]
                            Profile_out = profile[index] - mean_prof
                            data = np.array([time_out,Profile_out])
                            pulse_list.append(data.T)
                            pulse_width = hedge - ledge
                            pulse_width_err = np.sqrt(ledge_err[0]**2 + hedge_err[0]**2 + 9 * (ledge_err[1]**2 + hedge_err[1]**2))
                            pulse_width_list.append([pulse_width,pulse_width_err]) # width in pixel
                            if toa_int in time_out:
                                flag_rawtoa += 1

            elif len(fit_params) == 1:
                if pulsenum > 1:
                    BurstLabel.append('C')
                else:
                    BurstLabel.append('S')
                BurstLabel.append('S')
                index = np.array([index for index,i in  enumerate(section) if  i <= hedge and i >= ledge])
                time_out = section[index]
                Profile_out = profile[index] #- mean_prof
                data_out = np.array([time_out,Profile_out])
                pulse_list.append(data_out.T)
                pulse_width = hedge - ledge
                pulse_width_err = np.sqrt(ledge_err[0]**2 + hedge_err[0]**2 + 9 * (ledge_err[1]**2 + hedge_err[1]**2))
                pulse_width_list.append([pulse_width,pulse_width_err]) # width in pixel
                if toa_int in time_out:
                    flag_rawtoa += 1

            #Add the raw TOA to the pulse_list
            if flag_rawtoa == 0:
                burstnum += 1
                BurstLabel.append('S')
                print('Raw TOA not detected!')
                box_backup = self.Weff # Unit: ms
                box_int = np.ceil(box_backup /(self.tsamp * self.Tdownsamp) / 1000).astype(int)
                time_out = section[toa_int-box_int:toa_int+box_int]
                Profile_out = profile[time_out]
                data_out = np.array([time_out,Profile_out])
                pulse_list.append(data_out.T)
                pulse_width = 2 * box_int
                pulse_width_err = 1
                pulse_width_list.append([pulse_width,pulse_width_err]) # width in pixel
        
            #sort the pulse_list by the order of time
            pulse_sequence = np.array([i[0,0] for i in pulse_list])
            sorted_sequence = sorted(range(len(pulse_sequence)), key=lambda i: pulse_sequence[i])
            pulse_list = [pulse_list[i] for i in sorted_sequence]
            pulse_width_list = [pulse_width_list[i] for i in sorted_sequence]
            BurstLabel = [BurstLabel[i] for i in sorted_sequence]
            # prof_size = int(profile.size)
            # tolerance = .3
            # tol_bin = int(prof_size*tolerance)
            
            snr_peak = []
            snr_burst = []
            for index,i in enumerate(pulse_list):
                xaxis = i[:,0]#* tsamp * 1000 * Tdownsamp -100     #Time
                intensity = i[:,1]
                #profile *= 
                #intensity = profile[xaxis.astype(int)]  #Prof_max
                #mean_prof,std_prof,flag_std = self.find_coldsky(profile)#*Prof_max
                area = np.sum(intensity)
                peak = np.max(intensity)

                # Weff_point = area/peak
                # precision = len(str(self.tsamp*self.Tdownsamp*1000).split('.')[1])
                # Weff = round(Weff_point*self.tsamp*self.Tdownsamp*1000., precision) 
                # print(Weff,' ms')
                # t_bin =  int(round(Weff_point))
                # print(t_bin)
                # retol_bin = int(tol_bin/t_bin+.2)
                
                # if flag_std < .5:
                #     binbg_left = profile[0:int(t_bin*retol_bin)].reshape(retol_bin,t_bin).sum(axis=-1) * Prof_max
                #     binbg_std = np.std(binbg_left)
                #     binbaseline = np.mean(binbg_left)
                # else:
                #     binbg_right = profile[int(prof_size-t_bin*retol_bin):prof_size].reshape(retol_bin,t_bin).sum(axis=-1)
                #     binbg_std = np.std(binbg_right)
                #     binbaseline = np.mean(binbg_right)

                snr_peak.append(peak / std_prof)
                snr_burst.append(area / std_prof)

            self.pulse_width_list = pulse_width_list
            self.split_toas = fit_params,pulse_list,burstnum, BurstLabel, snr_peak, snr_burst
        else:
            pulse_list = []
            pulse_width_list = []

            burstnum = 1
            BurstLabel = ['SUS']
            print('Raw TOA not detected (identified)! ')
            box_backup = 2*self.Weff # Unit: ms
            box_int = np.ceil(box_backup /(self.tsamp * self.Tdownsamp) / 1000).astype(int)
            time_out = section[toa_int-box_int:toa_int+box_int]
            Profile_out = profile[time_out]
            data_out = np.array([time_out,Profile_out])
            pulse_list.append(data_out.T)
            pulse_width = 2 * box_int
            pulse_width_err = 1
            pulse_width_list.append([pulse_width,pulse_width_err]) # width in pixel

            area = np.sum(Profile_out)
            peak = np.max(Profile_out)
            snr_peak = [peak / std_prof]
            snr_burst = [area / std_prof]
            self.pulse_width_list = pulse_width_list
            self.split_toas = None,pulse_list,burstnum, BurstLabel, snr_peak, snr_burst


    def find_coldsky(self, array, percentile=.2):
        """
        Find the cold sky region from profile or bandpass.
        """
        #Normalization
        #array -= np.min(array)
        #array /= np.max(array)
        std_head = np.std(array[:int(len(array)*percentile)])
        std_tail = np.std(array[int(len(array)*(1-percentile)):])

        # #correction for some burst clusters
        # std_head = np.std(array[:int(len(array)*percentile)])
        # std_tail = np.std(array[int(len(array)*.2):int(len(array)*.4)])
        if std_head < std_tail:
            flag_std = percentile
            std_out = std_head
            mean_out = np.mean(array[:int(len(array)*percentile)])
        else:
            flag_std = 1-percentile
            std_out = std_tail
            mean_out = np.mean(array[int(len(array)*(1-percentile)):])

        return mean_out, std_out, flag_std

    def bp_split(self):
        freq,bandpass,width,profile = self.downsamp_bpprof()
        #Normalization
        profile -= np.min(profile)
        profile /= np.max(profile)
        mean,std,flag_std = self.find_coldsky(profile)
        data_downsamp = self.downsamp_data()
        Twid,Fwid = data_downsamp.shape
        self.baseline_data = (data_downsamp[:int(Twid*flag_std),:] if flag_std < .5 else data_downsamp[int(Twid*flag_std):,:]).astype(np.float64)
        # print(self.baseline_data)
        baseline = np.mean(self.baseline_data,axis=0).transpose().astype(np.float64)
        data_downsamp -= baseline #*remove the baseline*
        bplist = []
        bpnamelist = []
        Freq_peak_list = []

        ###
        box_backup = self.Weff  #(unit:ms)
        box_int = np.ceil(box_backup /(self.tsamp * self.Tdownsamp) / 1000).astype(int)
        ###
        toa_int = np.argmin(abs(width))

        fit_params,pulse_list,burstnum,BurstLabel, snr_peak, snr_burst = self.split_toas
        flag_rawtoa = 1 # flag to test if the raw toa is detected (not needed actually)
        #if fit_params is None:
        #Now self.split_toas is unified 
        # if type(self.split_toas) != str and type(self.split_toas) != np.ndarray:
        for index,i in enumerate(pulse_list):
            xaxis = i[:,0]#* tsamp * 1000 * Tdownsamp -100     #Time
            intensity = i[:,1]
            
            bandpass_split = data_downsamp[xaxis.astype(int),:].mean(axis=0)
            #bplist.append(bandpass_split)

            if toa_int in xaxis.astype(int):
                flag_rawtoa += 1
            peak_toa_idx = np.argwhere(intensity==intensity.max())[0]
            peak_toa = width[xaxis.astype(int)][peak_toa_idx] / 1000 + self.toa
            bpname = f'{self.date}_{self.filenum}_{peak_toa[0]:.4f}s_Td{self.Tdownsamp}_Fd{self.Fdownsamp}_SNRp{snr_peak[index]:.1f}_SNRb{snr_burst[index]:.1f}_{BurstLabel[index]}' + '.bp.npy'
            #bp_file = np.column_stack((freq,bandpass_split/np.max(bandpass_split)))
            bp_file = np.column_stack((freq,bandpass_split/np.std(self.baseline_data,axis=0)))
            #bp_file = np.column_stack((freq,bandpass_split))
            freq_peak = freq[np.argmax(bandpass_split/np.std(self.baseline_data,axis=0))]
            Freq_peak_list.append(freq_peak)
            bplist.append(bp_file)
            bpnamelist.append(bpname)
                #np.save(bpname,bp_file)
            
            # if flag_rawtoa:
            #     print('Raw TOA not detected!')
            #     prof_backup = profile[toa_int-box_int:toa_int+box_int]
            #     bp_backup = data_downsamp[toa_int-box_int:toa_int+box_int,:].mean(axis=0)
            #     snr_peak = prof_backup.max() / std
            #     snr_burst = prof_backup.sum() / std 
            #     bpname = f'{self.date}_{self.filenum}_{self.toa:.4f}s_Td{self.Tdownsamp}_Fd{self.Fdownsamp}_SNRp{snr_peak:.1f}_SNRb{snr_burst:.1f}_SUS' + '.bp.npy'
            #     bp_file = np.column_stack((freq,bp_backup/np.max(bp_backup)))
            #     bplist.append(bp_file)
            #     bpnamelist.append(bpname)
            #     #np.save(bpname,bp_file)
                
        # else:
        #     snr_peak = profile.max() / std
        #     snr_burst = profile[toa_int-box_int:toa_int+box_int].sum()/std
        #     bp_backup = data_downsamp[toa_int-box_int:toa_int+box_int,:].mean(axis=0)
        #     #bplist.append(bp_backup)
        #     bpname = f'{self.date}_{self.filenum}_{self.toa:.4f}s_Td{self.Tdownsamp}_Fd{self.Fdownsamp}_SNR{snr_peak:.1f}_SNRb{snr_burst:.1f}_SUS' + '.bp.npy'
        #     bp_file = np.column_stack((freq,bp_backup/np.std(self.baseline_data,axis=0)))
        #     #bp_file = np.column_stack((freq,bandpass_backup))
        #     freq_peak = freq[np.argmax(bp_backup)]
        #     Freq_peak_list.append(freq_peak)
        #     bplist.append(bp_file)
        #     bpnamelist.append(bpname)
        #     #np.save(bpname,bp_file)
            
        self.bplist = bplist
        self.bpnamelist = bpnamelist
        self.Freq_peak_list = Freq_peak_list

    def freq_range_cdf_unified(self,freq, bandpass, snr_burst, cdf_low=.05, cdf_upp=.95):
        #plt.plot(bandpass)
        #bandpass -= np.min(bandpass)
        
        smoothed_bp = smooth(bandpass,snr_burst) #perfrom the mean filter to enhance the S/N ratio
        #plt.plot(bandpass)
        mean,std,_ = self.find_coldsky(smoothed_bp)
        #smoothed_bp -= np.min(smoothed_bp)
        #plt.plot(bandpass)
        #find peaks and fit gaussian using the highest one.
        nppeaks = self.find_peaks_bpprof(smoothed_bp,mean,std)
        if nppeaks.shape[1] != 0:
            #print('Number of significant peaks:',len(nppeaks[0]))
            info = nppeaks[:,nppeaks[3,:].argmax()]
            center = freq[info[0].astype(int)]
            ledge = freq[info[1].astype(int)]
            redge = freq[info[2].astype(int)]
            width_signal  = redge - ledge
            peak = info[3]
            bound =     ([peak-3*std,center-0.5*width_signal,0,-5*std], [peak+3*std,center+0.5*width_signal,3*width_signal,5*std])
            popt,pcov =  curve_fit(gauss,freq,smoothed_bp,bounds=bound,maxfev=10000)
            a,b,c,d = popt
        else:
            center = 1250
            ledge = 1000
            redge = 1500
            width_signal  = redge - ledge
            peak  = .9
            bound = ([peak-3*std,center-0.5*width_signal,0,-5*std], [peak+3*std,center+0.5*width_signal,3*width_signal,5*std])
            popt,pcov =  curve_fit(gauss,freq,smoothed_bp,bounds=bound,maxfev=10000)
            a,b,c,d = popt

        #print('freq G goes: ',edge_index_gaussian,freq[edge_index_gaussian])
        #ensure the equivalent coverage with the Gaussian fit
        if cdf_low == 0.05 and cdf_upp == 0.95:
            cdf_low,cdf_upp = .0161, .9839 
        elif cdf_low == .25 and cdf_upp == .75:
            cdf_low,cdf_upp = .12075, .87925
        
                # ========== 频段反转检测 ==========
        # 找到最接近1250 MHz的索引
        center_freq_idx = np.argmin(np.abs(freq - 1400))#not that central
        # 检查该位置的CDF值
        # 先计算初始CDF用于判断
        cdf_check = np.cumsum(bandpass)
        
        # 判断是否需要反转
        # 如果中心频率处的累积分布 < 0.5，说明大部分能量在高频段，需要反转
        needs_reverse = False
        if cdf_check.max() > 0:  # 避免除零
            cdf_check_norm = cdf_check / cdf_check.max()
            if cdf_check_norm[center_freq_idx] < 0.5:
                needs_reverse = True
        # 如果需要反转，则反转所有数组
        if needs_reverse:
            freq = freq[::-1]
            bandpass = bandpass[::-1]
            smoothed_bp = smoothed_bp[::-1]
        
        #threshold cutoff
        diff_cut = 5*std
        threshold = [diff_cut] * len(smoothed_bp)
        cross_indices = find_intersection_indices(threshold, smoothed_bp)
        #normalization of cdf
        filtered_cdf = np.cumsum(smoothed_bp)
        filtered_cdf /= filtered_cdf.max()
        cdf_diff = np.diff(filtered_cdf)
        cdf_diff /= cdf_diff.max()#actually not needed anymore

        #if cdf is ideal: percentile selection
        cdf_low_int = np.argmin(np.abs(filtered_cdf - cdf_low))
        cdf_upp_int = np.argmin(np.abs(filtered_cdf - cdf_upp))
        peak_index = np.argmax(smoothed_bp)
        
        if len(cross_indices) == 0:
            #print("No Significant burst found. Maybe a weak one. ")
            Note = 'Susp'
            edge_index = [0, -1]
        else: 
            UppEdge_index = [i for i in cross_indices if (i > peak_index)]
            UppEdge_index = UppEdge_index[0] if len(UppEdge_index) != 0 else cdf_upp_int

            if len(cross_indices) == 1:#for band-limited burst
                
                cdf_low_int = cross_indices[0]
                cdf_upp_int = len(smoothed_bp)-1 if smoothed_bp[-1] > diff_cut else 0 
                
                cdf_low_int, cdf_upp_int = min(cdf_low_int, cdf_upp_int), max(cdf_low_int, cdf_upp_int)
                
                Note = 'Out'
            elif len(cross_indices) == 2:
                #print('Seemingly normal.')     
                Note = 'Norm'
                if UppEdge_index < cdf_upp_int:
                    cdf_low_int,cdf_upp_int = cross_indices
            else: 
                #print('Maybe split by RFI mask.')
                Note = 'Split'
                cdf_low_int = min(min(cross_indices),cdf_low_int)
                cdf_upp_int = max(max(cross_indices),cdf_upp_int)

            #Correction for band-limited narrow burst
            if filtered_cdf[center_freq_idx] < cdf_upp: #manual threshold, or goes to W50
                cdf_upp_int = UppEdge_index
            
            edge_index = [cdf_low_int,cdf_upp_int]#final edge index
        #print('edge index: ',edge_index)
        

        Weff = np.sqrt(2 * np.log(1/ (1 - (cdf_upp-cdf_low)))) #W90 or W50; depends
        freq_range_Gaussian = [b, c]
        edge_index_gaussian = [np.argmin(abs(freq - (b - Weff * c))), np.argmin(abs(freq - (b + Weff * c)))]
        edge = freq[edge_index]

        if needs_reverse:
            edge = edge[::-1]
            edge_index_gaussian = edge_index_gaussian[::-1]
            
        #bandpass -= np.min(bandpass)
        #plt.plot(bandpass)
        bp_gaussian = bandpass[edge_index_gaussian[0]:edge_index_gaussian[1]]
        SNR_efficiency_gaussian = np.sum(bp_gaussian)/np.sqrt((abs(freq[edge_index_gaussian[1]]-freq[edge_index_gaussian[0]])/self.fsamp))
        #print('Integral SNR of gaussian goes:',np.sum(bp_gaussian)/np.sqrt(freq[edge_index_gaussian[1]]-freq[edge_index_gaussian[0]]))
        bp_cdf = bandpass[edge_index[0]:edge_index[1]]
        SNR_efficiency_cdf = np.sum(bp_cdf)/np.sqrt((abs(freq[edge_index[1]]-freq[edge_index[0]])/self.fsamp))
        #print('Integral SNR of cdf goes:',np.sum(bp_cdf)/np.sqrt(freq[edge_index[1]]-freq[edge_index[0]]))
        return freq_range_Gaussian, edge, Note, SNR_efficiency_gaussian, SNR_efficiency_cdf

    def boostrap(self,freq_downsamp,bandpass,snr_burst,cdf_low=0.05,cdf_upp=0.95):
        
        maskchannel = np.where(bandpass == np.ma.masked)
        # cdf = np.cumsum(bandpass)
        # cdf = np.delete(cdf,maskchannel)
        freq_downsamp = np.delete(freq_downsamp,maskchannel)
        bandpass = np.delete(bandpass,maskchannel)
        nchan = len(freq_downsamp)
        num_samples = nchan//2
        mean_value = []
        result = []
        func = self.freq_range_cdf_unified #Ver.2 
        for _ in range(num_samples):
            channels = np.random.choice(np.arange(nchan),size=nchan)
            freq_cdf = freq_downsamp[channels]
            bandpass_cdf = bandpass[channels]
            sorted_indices = np.argsort(freq_cdf)
            freq_cdf = freq_cdf[sorted_indices]
            bandpass_cdf = bandpass_cdf[sorted_indices]

            bootstrap_results = func(freq_cdf,bandpass_cdf,snr_burst,cdf_low,cdf_upp)
            result.append(bootstrap_results)
        return result

    def cal_BW(self,cdf_low=0.05,cdf_upp=0.95):
        self.bp_split()
        BWlist_Gauss = []
        BWlist_CDF = []
        notelist = []
        SNRint_list = []
        for i,bpfile in enumerate(self.bplist):
            freq = bpfile[:,0]
            bandpass = bpfile[:,1]
            maskchannel = np.where(np.std(self.baseline_data,axis=0) == np.ma.masked)
            freq = np.delete(freq,maskchannel)
            bandpass = np.delete(bandpass,maskchannel)  
            
            filename = self.bpnamelist[i]
            snr_burst = float(filename.split('SNRb')[1].split('_')[0])
            result = self.freq_range_cdf_unified(freq,bandpass,snr_burst,cdf_low,cdf_upp) #Ver.2
            SNRint_list.append([result[-2],result[-1]])
            #print(result[-1]/result[-2])
            result_bstp = self.boostrap(freq,bandpass,snr_burst,cdf_low,cdf_upp)
            Freqrange_Gauss = result[0]
            Freqrange_std_Gauss = np.std(np.array([i[0] for i in result_bstp]),axis=0)
            Freqrange_CDF = result[1]
            Freqrange_std_CDF = np.std(np.array([i[1] for i in result_bstp]),axis=0)
            notes = result[2] 

            BWlist_Gauss.append([Freqrange_Gauss,Freqrange_std_Gauss])
            BWlist_CDF.append([Freqrange_CDF,Freqrange_std_CDF])
            notelist.append(notes)
        
        self.SNRint_list = SNRint_list
        self.BW_gauss = BWlist_Gauss
        self.BW_cdf = BWlist_CDF
        self.BW_note = notelist



    def flux_recal(self,cdf_low=0.05,cdf_upp=0.95):
        flux = self.flux
        scaling = self.flux_scaling
        SFerr = self.SFerr
        freq,bandpass,width,profile = self.downsamp_bpprof()
        data_downsamp = self.downsamp_data()
        self.cal_BW(cdf_low,cdf_upp)
        
        
        def cal_fluence(TimeSeries,FreqSeries, lowFreq, uppFreq, BWerr, scaling, SFerr):
            precision = len(str(self.tsamp*self.Tdownsamp*1e3).split('.')[1])
            BW = (uppFreq - lowFreq)
            lowFreq_index = np.argmin(abs(FreqSeries - lowFreq))
            uppFreq_index = np.argmin(abs(FreqSeries - uppFreq))
            Prof_div_raw = data_downsamp[:,lowFreq_index:uppFreq_index].sum(axis=1)
            mean,std,_ = self.find_coldsky(Prof_div_raw)
            area = np.sum(Prof_div_raw[TimeSeries]-mean)
            peak = np.max(Prof_div_raw[TimeSeries]-mean)
            Weff = abs(area / peak)
            area_err = np.sqrt(Weff*self.Tdownsamp) * std #std_TdWeff
            Weff = (Weff * self.Tdownsamp * self.tsamp * 1000).round(precision) #Unit: ms
            Weff_err = np.sqrt((area_err/peak)**2 + (Weff / std**2)**2) * self.Tdownsamp * self.tsamp * 1000 #Unit: ms

            flux = peak * scaling / (uppFreq - lowFreq)  #(unit: mJy)
            fluence = flux * Weff #(unit: mJy ms)
            fluxerr = np.sqrt((SFerr * peak / BW)**2 + (BWerr * scaling * peak / BW**2)**2 + (scaling / BW * std)**2) #Unit: mJy
            fluenceerr = np.sqrt((fluxerr * Weff_err)**2 + (Weff_err * flux)**2 + fluence**2 * (BWerr/BW)**2) #Unit: mJy ms
            
            return Weff,Weff_err,flux,fluxerr,fluence,fluenceerr

        Weff_list_gauss = []
        flux_list_gauss = []
        fluence_list_gauss = []
        Weff_list_cdf = []
        flux_list_cdf = []
        fluence_list_cdf = []
        Weff_list_fullBW = []
        flux_list_fullBW = []
        fluence_list_fullBW = []

        # if type(self.split_toas) != str and type(self.split_toas) != np.ndarray:
        fit_params,pulse_list,burstnum, BurstLabel, snr_peak, snr_burst = self.split_toas
        # else:
        #     pulse_list = '0'
        for i,pulse_div in enumerate(pulse_list):
            # if pulse_list == '0':
            #     xaxis = np.where(abs(width) < self.Weff)[0] # Backup for non-detection
            # else:
            xaxis = pulse_div[:,0].astype(int)
            mu,sigma = self.BW_gauss[i][0]
            muerr,sigmaerr = self.BW_gauss[i][1]
            Weff = np.sqrt(2 * np.log(1/ (1 - (cdf_upp-cdf_low)))) #W90 or W50
            lowFreq_gauss = max(mu - Weff*sigma,freq[0])
            uppFreq_gauss = min(mu + Weff*sigma,freq[-1])
            lowFreq_err_gauss = np.sqrt(muerr**2 + (Weff*sigmaerr)**2)
            uppFreq_err_gauss = np.sqrt(muerr**2 + (Weff*sigmaerr)**2)
            BW_err_gauss = np.sqrt(lowFreq_err_gauss**2 + uppFreq_err_gauss**2) / 2
            Weff,Weff_err,flux,fluxerr,fluence,fluenceerr = cal_fluence(xaxis,freq,lowFreq_gauss,uppFreq_gauss,BW_err_gauss,scaling,SFerr)
            Weff_list_gauss.append([Weff,Weff_err])
            flux_list_gauss.append([flux,fluxerr])
            fluence_list_gauss.append([fluence,fluenceerr])
            
            

            lowFreq_cdf, uppFreq_cdf = self.BW_cdf[i][0]
            lowFreq_err_cdf,uppFreq_err_cdf = self.BW_cdf[i][1]
            BW_err_cdf = np.sqrt(lowFreq_err_cdf**2 + uppFreq_err_cdf**2) / 2
            Weff,Weff_err,flux,fluxerr,fluence,fluenceerr = cal_fluence(xaxis,freq,lowFreq_cdf,uppFreq_cdf,BW_err_cdf,scaling,SFerr)
            Weff_list_cdf.append([Weff,Weff_err])
            flux_list_cdf.append([flux,fluxerr])
            fluence_list_cdf.append([fluence,fluenceerr])
            
            Weff,Weff_err,flux,fluxerr,fluence,fluenceerr = cal_fluence(xaxis,freq,freq[0],freq[-1],0,scaling,SFerr)

            Weff_list_fullBW.append([Weff,Weff_err])
            flux_list_fullBW.append([flux,fluxerr])
            fluence_list_fullBW.append([fluence,fluenceerr])

        self.Weff_gauss = Weff_list_gauss
        self.flux_gauss = flux_list_gauss
        self.fluence_gauss = fluence_list_gauss
        self.Weff_cdf = Weff_list_cdf
        self.flux_cdf = flux_list_cdf
        self.fluence_cdf = fluence_list_cdf
        self.Weff_fullBW = Weff_list_fullBW
        self.flux_fullBW = flux_list_fullBW
        self.fluence_fullBW = fluence_list_fullBW

        print(f'Calculated the flux and fluence of all the split bursts at *{(cdf_upp-cdf_low)*100:.2f}%* of spectra.')


    def dynspec_extract(self,data_W50 = None,cdf_low=0.05,cdf_upp=0.95,save_opt=1):
        freq,bandpass,width,profile = self.downsamp_bpprof()
        
        mean,std,_ = self.find_coldsky(profile)
        data_downsamp = self.downsamp_data()
        maskchannel = np.where(np.std(self.baseline_data,axis=0) == np.ma.masked)[0]
        data_downsamp -= np.mean(data_downsamp,axis=0).transpose().astype(np.float64)
        
        #self.cal_BW()

        font = {
                'family': 'DejaVu Serif',
                'size': 16}
        # if type(self.split_toas) == tuple:
        pulsenum = len(self.split_toas[1])
       
        fig = plt.figure(figsize=(8 + 4*pulsenum, 20),dpi=100)
        grid = GridSpec(12, 7 + 3*pulsenum, wspace=0, hspace=0)
        
        #dynspec
        ax = fig.add_subplot(grid[4:12, 0:7])
        scaling = 1
        plotDataFG = np.exp(data_downsamp / np.max(data_downsamp) + 1).T
        plotDataFGAvg = np.mean(plotDataFG)
        plotDataFGstd = np.std(plotDataFG)
        plotVmin = plotDataFGAvg - 1.5 * plotDataFGstd * scaling
        plotVmax = plotDataFGAvg + 3. * plotDataFGstd * scaling

        ax.imshow(plotDataFG, aspect='auto', origin='lower', cmap='magma',vmin=plotVmin, vmax=plotVmax,extent=[width[0], width[-1],freq[0], freq[-1]])
        ax.scatter([width[0]]*len(maskchannel),freq[maskchannel],color='red',s=50)
        ax.text(-self.box,1480,f'DM: {self.DM:.2f} pc/cc',fontsize=20,color='white')
        if hasattr(self,'flux'):
            ax.set_xlabel(f'TOA - {self.toa}s (ms)   Flux: {self.flux:.1f} mJy    Fluence: {self.fluence:.1f} mJy ms',font=font)
        else: 
            ax.set_xlabel(f'TOA - {self.toa}s (ms)',font=font)
        #ax.set_xlim(width[0], width[-1])
        ax.set_ylabel('Frequency (MHz)',font=font)
        ax.set_ylim(1000,1500)

        ax = fig.add_subplot(grid[1:4, 0:7])

        #if type(self.split_toas) == tuple: # only when there are confirmed split bursts
        fit_params,pulse_list,burstnum, BurstLabel, snr_peak, snr_burst = self.split_toas
        for index,i in enumerate(pulse_list):
            xaxis = i[:,0]#* tsamp * 1000 * Tdownsamp -100     #Time
            #intensity = data_downsamp[xaxis.astype(int),:].sum(axis=1)
            intensity = profile[xaxis.astype(int)]
            bandpass_split = data_downsamp[xaxis.astype(int),:].sum(axis=0)
            #bplist.append(bandpass_split)

            peak_toa_idx = np.argwhere(intensity==intensity.max())[0]
            ax.plot(width[xaxis.astype(int)],intensity,label='Burst {}'.format(index + 1),zorder=5)

            ax.axvline(x=width[xaxis.astype(int)][peak_toa_idx],linestyle='--',alpha=0.4)
            #print(width[xaxis.astype(int)][peak_toa_idx], 1, burstnum[index])
            ax.text(width[xaxis.astype(int)][peak_toa_idx], profile.max(), BurstLabel[index], fontsize=20, ha='center', va='bottom', color='black',font=font)
        ax.axvspan(width[pulse_list[0][0,0].astype(int)],width[pulse_list[-1][-1,0].astype(int)], alpha=0.2, color='gray')
        # else:
        #     snr_peak = profile.max() / std
        #     box_backup = self.Weff #(unit:ms)
        #     box_int = np.ceil(box_backup /(self.tsamp * self.Tdownsamp) / 1000).astype(int)
        #     toa_int = np.argmin(abs(width))
        #     snr_burst = profile[toa_int-box_int:toa_int+box_int].sum()/std/(box_int * 2)
        #     ax.axvline(x=width[toa_int],linestyle='--',alpha=0.4)
        #     ax.axvspan(width[toa_int-box_int],width[toa_int+box_int], alpha=0.2, color='gray')
        
        ax.plot(width,profile,color='black')
        ax.text(0,1,f'{self.date}_{self.filenum}_{self.toa:.3f}',transform=ax.transAxes,font=font,ha='left',va='top')

        ax.set_xlim(width[0], width[-1])
        #ax.set_ylim(.9*profile.min(),1.1*profile.max())
        ax.set_axis_off()
        ax.set_title('Pulse Profile',loc='right',font=font,ha='right',va='top')

        #plot bp per burst
        #self.flux_recover()
        for i,bpfile in enumerate(self.bplist):
            #print(bpfile[:,1])
            ax = fig.add_subplot(grid[4:12, 7+3*i:7+3*(i+1)])
            freq_i = bpfile[:,0]
            bandpass = bpfile[:,1]
            #bandpass /= max(bandpass) #diff. between np.max and max
            #print(bandpass)
            maskchannel = np.where(np.std(self.baseline_data,axis=0) == np.ma.masked)
            freq_i = np.delete(freq,maskchannel)
            bandpass = np.delete(bandpass,maskchannel) 
            bandpass /= max(bandpass)
            

            filename = self.bpnamelist[i]
            snr_burst = float(filename.split('SNRb')[1].split('_')[0])
            #maskchannel = np.where(np.std(self.baseline_data,axis=0) == 0)

            Weff = np.sqrt(2 * np.log(1/ (1 - (cdf_upp-cdf_low)))) #W90 or W50
            mu,sigma = self.BW_gauss[i][0]
            freq_low = mu - Weff*sigma
            freq_upp = mu + Weff*sigma
            freq_cen = (freq_low+freq_upp)/2

            #band-limited
            freq_low = max(freq[0],freq_low)
            freq_upp = min(freq[-1],freq_upp)

            
            ax.plot(bandpass,freq_i,color='black',alpha=.8)
            ax.hlines(freq_low,-1,1,color='#c86d7f',linestyle='-')
            ax.hlines(freq_upp,-1,1,color='#da6d83',linestyle='-')
            ax.hlines(freq_cen,-1,1,color='#dc541b',linestyle='--',alpha=.2)
            ax.set_xlim(-.2,1)
            ax.set_ylim(1000,1500)
            ax.set_axis_off()
            
            flag = 'Susp'
            SNRint_gaussian = self.SNRint_list[i][0]
            SNRint_cdf = self.SNRint_list[i][1]

            ratio = SNRint_cdf/SNRint_gaussian
            if ratio > 1:
                flag = 'C'
            elif ratio < 1:
                flag = 'G'
                ratio = 1/ratio
            elif ratio == 1:
                flag = 'A'

            ax.text(0.2, 1690, f"Burst {i+1}",font=font)
            ax.text(0, 1670, f"SNR: {snr_burst:.1f} {flag} {ratio:.1f}",font=font,ha='left')
            if data_W50 is not None:
                ax.text(1, 1670, f"C50: {float(data_W50[i][38])/SNRint_gaussian:.1f}",font=font,ha='right')
            

            if hasattr(self,'flux_gauss'):
                ax.text(0,1650,r'$\mathrm{S}_\nu$'+f' (G): {self.flux_gauss[i][0]:.0f} +/- {self.flux_gauss[i][1]:.1f} mJy',font=font, ha='left')
                ax.text(0,1630,r'$\mathrm{F}_\nu$'+f' (G): {self.fluence_gauss[i][0]:.0f} +/- {self.fluence_gauss[i][1]:.1f} mJy ms',font=font, ha='left')
                ax.text(0,1610,r'$\mathrm{S}_\nu$'+f' (C): {self.flux_cdf[i][0]:.0f} +/- {self.flux_cdf[i][1]:.1f} mJy',font=font, ha='left')
                ax.text(0,1590,r'$\mathrm{F}_\nu$'+f' (C): {self.fluence_cdf[i][0]:.0f} +/- {self.fluence_cdf[i][1]:.1f} mJy ms',font=font, ha='left')
            elif hasattr(self,'CAL_gauss'):
                CALdata_G = self.CAL_gauss[i]
                CALdata_C = self.CAL_cdf[i]
                prof_i = pulse_list[i]
                xaxis = prof_i[:, 0]
                intensity = prof_i[:, 1]    
                peak_toa_idx = np.argwhere(intensity == intensity.max())[0][0]

                flux_gauss, flux_err_gauss = CALdata_G[0][peak_toa_idx] * 1e3, CALdata_G[1][peak_toa_idx] * 1e3
                fluence_gauss, fluence_err_gauss = CALdata_G[2].mean() * 1e6, CALdata_G[3].mean() * 1e6      
                flux_cdf, flux_err_cdf = CALdata_C[0][peak_toa_idx] * 1e3, CALdata_C[1][peak_toa_idx] * 1e3
                fluence_cdf, fluence_err_cdf = CALdata_C[2].mean() * 1e6, CALdata_C[3].mean() * 1e6    

                ax.text(0,1650,r'$\mathrm{S}_\nu$'+f' (G): {flux_gauss:.0f} +/- {flux_err_gauss:.1f} mJy',font=font, ha='left')
                ax.text(0,1630,r'$\mathrm{F}_\nu$'+f' (G): {fluence_gauss:.0f} +/- {fluence_err_gauss:.1f} mJy ms',font=font, ha='left')
                ax.text(0,1610,r'$\mathrm{S}_\nu$'+f' (C): {flux_cdf:.0f} +/- {flux_err_cdf:.1f} mJy',font=font, ha='left')
                ax.text(0,1590,r'$\mathrm{F}_\nu$'+f' (C): {fluence_cdf:.0f} +/- {fluence_err_cdf:.1f} mJy ms',font=font, ha='left')
            
            ax.text(0,1570,f'G: {freq_low:.0f} - {freq_upp:.0f} MHz',font=font, ha='left')
            
            freq_low,freq_upp = self.BW_cdf[i][0]
            freq_low = max(freq[0],freq_low)
            freq_upp = min(freq[-1],freq_upp)
            freq_cen = (freq_low+freq_upp)/2    
            ax.hlines(freq_low,-1,1,color='#0b328c',linestyle='-.',alpha=.4)
            ax.hlines(freq_upp,-1,1,color='#0b328c',linestyle='-.',alpha=.4)
            ax.text(0,1550,f'C: {freq_low:.0f} - {freq_upp:.0f} MHz',font=font, ha='left')
            if data_W50 is not None:
                
                freq_low_W50,freq_upp_W50 = [float(f) for f in data_W50[i][26:28]]
                #freq_cen = (freq_low+freq_upp)/2
                ax.hlines(freq_low_W50,-1,1,color='#232629',linestyle=':',alpha=.4)
                ax.hlines(freq_upp_W50,-1,1,color='#c8d0d3',linestyle=':',alpha=.4)
                ax.text(0,1530,f'C50: {freq_low_W50:.0f} - {freq_upp_W50:.0f} MHz',font=font, ha='left')

            ax.text(0.2,1510,f"{self.BW_note[i]}",font=font, ha='left')

            
            ax2 = ax.twiny()
            cdf = smooth(np.cumsum(bandpass),snr_burst)
            #cdf /= np.max(cdf)
            smoothed_bp = smooth(bandpass,snr_burst)
            smoothed_bp /= max(smoothed_bp)
            ax2.plot(smoothed_bp,freq_i,color='#c3d9d6')
            smoothed_cdf = smooth(cdf,snr_burst)
            smoothed_cdf /= max(smoothed_cdf)
            # print(smoothed_cdf)
            # print(smoothed_bp)
            ax2.plot(smoothed_cdf,freq_i,color='#ba83b7',alpha=.5)
            ax2.set_xlim(0,1)
            ax2.set_axis_off()

        imgname = f'{self.date}_{self.filenum}_{self.toa:.4f}s_Td{self.Tdownsamp}_Fd{self.Fdownsamp}_B{str(int(self.BurstID)).zfill(5)}.png'
        print('Output quick image: ',imgname)
        if save_opt:
            plt.savefig(self.PATH + imgname)
        plt.show()
        plt.close(fig)


    def get_analysis_data(self):
            """
            as is named
            - Designed for Spectroscopic Statistics
            """
            # 1. 提取初始数据
            freq, bandpass, width, profile = self.downsamp_bpprof()
            # split_toas = self.split_toas # 在方法内部直接使用 self.split_toas
            # BW_note = self.BW_note     # 在方法内部直接使用 self.BW_note

            all_data = [] # 用于存储每个 Note_bp 循环的结果，虽然您的原代码只生成了一个 data 列表
                        # 但是因为循环体结束于 data 赋值，所以假设您希望对每个 Note_bp 生成一个数据项
                        # 如果您只想要最后一个 data，则不需要这个列表。
                        # 根据您的代码结构，我将返回循环中生成的最后一个 data 列表。

            for i, Note_bp in enumerate(self.BW_note):
                # --- 2. 高斯拟合参数计算 ---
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
                Weff_gauss, Weff_err_gauss = self.Weff_gauss[i] # 未在最终 data 列表中使用
                flux_gauss, flux_err_gauss = self.flux_gauss[i]
                fluence_gauss, fluence_err_gauss = self.fluence_gauss[i]
                SNR_int_gaussian = self.SNRint_list[i][0]                

                # CDF
                BW_cdf_data, BW_err_cdf_data = self.BW_cdf[i]
                LowFreq_cdf, UppFreq_cdf = BW_cdf_data
                LowFreq_cdf_err, UppFreq_cdf_err = BW_err_cdf_data
                BW_cdf = UppFreq_cdf - LowFreq_cdf
                BW_err_cdf = np.sqrt(LowFreq_cdf_err**2 + UppFreq_cdf_err**2)
                Weff_cdf, Weff_err_cdf = self.Weff_cdf[i] # 未在最终 data 列表中使用
                flux_cdf, flux_err_cdf = self.flux_cdf[i]
                fluence_cdf, fluence_err_cdf = self.fluence_cdf[i]
                SNR_int_cdf = self.SNRint_list[i][1]
                # --- 4. 脉冲到达时间 (TOA) 和信噪比 (SNR) 处理 ---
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
                

                # --- 5. 计算 MJD ---
                # MJD = SMJD + ( 文件编号 * 采样时间 * 1024 * 子带数 + split_toa ) / 秒到天的转换因子
                if type(self.obsinfo) == list:
                    MJD = self.obsinfo['MJD_start'] + ((int(self.filenum) - 1) * self.obsinfo['Tfile'] + split_toa) / 86400
                else:
                    #obsinfo = self.obsinfo.iloc[[int(self.EpochNum[0])-1]] # mutiple epochs in a single day
                    mask = self.obsinfo['smjd'] < self.MJD
                    filtered = self.obsinfo[mask]
                    # 取最后一个
                    obsinfo = filtered.iloc[-1] if len(filtered) > 0 else None
                    MJD = obsinfo['smjd'] + ((int(self.filenum) - 1) * self.tsamp * 1024 * obsinfo['nsub'] + split_toa) / 86400 #Check

                # --- 6. 构建最终数据列表 ---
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
                    f'{Weff_gauss:.2f}',f'{Weff_err_gauss:.2f}', # 修正：原代码是 .2f，但没有前导零
                    f'{flux_gauss:.1f}', f'{flux_err_gauss:.1f}',
                    f'{fluence_gauss:.1f}',f'{fluence_err_gauss:.1f}', 
                    f'{SNR_int_gaussian:.2f}',
                    # CDF 结果
                    f'{LowFreq_cdf:.2f}', f'{UppFreq_cdf:.2f}', 
                    f'{LowFreq_cdf_err:.2f}', f'{UppFreq_cdf_err:.2f}', 
                    f'{BW_cdf:.2f}',f'{BW_err_cdf:.2f}', # 修正：原代码是 .2f，但没有前导零
                    f'{Weff_cdf:.2f}',f'{Weff_err_cdf:.2f}', # 修正：原代码是 .2f，但没有前导零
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
                return [] # 或根据实际需求返回错误或默认值
