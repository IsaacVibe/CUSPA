"""
Created on 6.10.2025
By: Wan-jin Lu
Aim: Cut the de-dispersed pulse from raw data into a 2D array

This script processes and analyzes radio astronomy data from PSRFITS files. It performs dedispersion, RFI (Radio Frequency Interference) masking, polarization merging, and Gaussian fitting to identify and characterize pulses in the data. The results are visualized and saved as images and text files.
Functions:
- dedisperse(data, dm, chan_freqs, tsamp): Dedisperses the input data based on the given dispersion measure (DM).
- RFI_mask(data, method='threshold', threshold=1.0): Masks RFI in the data using different methods (threshold, FFT, wavelet).
- polarization_merge(data, bounds, samp_per_subint): Merges polarization channels in the data.
- func(x, p): Gaussian function used for fitting.
- residuals(p, y, x): Calculates residuals for Gaussian fitting.
- gauss(x, a, b, c, d): Gaussian function used for curve fitting.
- points2ms(points, tsamp, tdownsamp): Converts data points to milliseconds.
- powerParabola(x, k, a, b): Power parabola function used for fitting bandpass data.

--------------------------------------

Inputs:
- Command-line arguments specifying various parameters such as ToA, Tboxwindow, startfreq, endfreq, TDownsamp, FDownsamp, DM, flux, fluence, filename, basebandStd, and optional scaling.
- PSRFITS file specified by the filename argument.
Outputs:
- Bandpass integrated by Gaussian-fitted profiles.
- Visualizations of the data and fitted profiles.
- Text files and CSV files containing the results of the analysis, including ToA, flux, fluence, and other parameters.
Usage:
Run the script with the required command-line arguments to process and analyze the PSRFITS data. The results will be saved as images and text files in the current directory.
"""

import argparse
import numpy as np
# import pyfits
#import fitsio
from astropy.io import fits
import os
import datetime as dt
from datetime import datetime
import pytz
from astropy.time import Time 
import time
import sys,re
from decimal import Decimal
import matplotlib

import pandas as pd
import matplotlib.pyplot as plt
#matplotlib.use("Agg")
from matplotlib.pyplot import Polygon
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import curve_fit
from scipy.optimize import leastsq
from scipy import integrate
from scipy import signal
from DeRFI import channel_zap_fft
starttime=datetime.now()
#-----------------------------
delta_DM_max = 20.0  # DM span of delta_DM
delta_Time = 25  # time span(ms) of delta_DM
n_DM = 1  # grid number of delta_DM
scaling = 1.0  # Scaling Dyn-colorbar strength region (0-n) = mean +/- (3sigma * scaling)
#

starttime = datetime.now()
secperday = 3600. * 24.

def get_args():
    args = argparse.ArgumentParser(description=""".""")
    args.add_argument("-t", "--toa", dest="toa", type=float, default=0, help="toa")
    args.add_argument("-w", "--window", dest="window", type=float, default=20, help="time window (unit: ms)")
    args.add_argument("-sf", "--startfreq", dest="startfreq", type=float, default=1000, help="startfreq")
    args.add_argument("-ef", "--endfreq", dest="endfreq", type=float, default=1500, help="endfreq")
    args.add_argument('-td', type=int, default=1, dest='tdsamp', help='time downsample')
    args.add_argument('-fd', type=int, default=1, dest='fdsamp', help='frequency downsample')
    args.add_argument("-dm", "--dm", dest="dm", type=float, default=527.7, help="dm")
    args.add_argument("-ID", "--ID", dest="burstID", type=str, help="burst ID")
    args.add_argument('-f', type=str, default="", dest='file', help='FITS file')
    args.add_argument('-b', type=float, default=1, dest='basebandStd', help='basebandStd')
    args = args.parse_args()
    return args


def dedisperse(data, dm, chan_freqs, tsamp):
    nt, nf = data.shape
    delay_time = (4148808.0 * dm * (1. / (chan_freqs[-1]) ** 2 - 1. / (chan_freqs) ** 2) / 1000.)
    delay_bins = np.round(delay_time / tsamp).astype("int64")
    dedispersed = np.zeros(data.shape, dtype=np.float32)
    delay_second = np.max(delay_time) - np.min(delay_time)
    for ii in range(nf):
        dedispersed[:, ii] = np.concatenate([data[-delay_bins[ii]:, ii], data[: -delay_bins[ii], ii], ])
    return dedispersed, delay_second

def RFI_mask(data, method='threshold', threshold=1.):
    '''RFI mask'''

    nchan = data.shape[1] // Fdownsamp
    RFIzap = 100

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
    elif method == 'wavelet':
        basename = os.path.splitext(filename)[0]
        if os.path.exists(basename + '_rfifind.npy'):
            mask0 = np.load(basename + '_rfifind.npy', allow_pickle=True, encoding='bytes')
            mask = np.unique(np.concatenate(mask0[subint_start:subint_end]).ravel())
            # mask = np.unique(mask//Fdownsamp)
            RFIzap = len(mask) / nchan * 100.
            if RFIzap > 25:
                mask = np.unique(mask0[subint_start].ravel())
                # mask = np.unique(mask//Fdownsamp)
        else:
            mask = RFI_mask(data, method='threshold', threshold=basebandStd)
    else:
        mask = RFI_mask(data, method='threshold', threshold=basebandStd)


    return mask

def polarization_merge(data, bounds, samp_per_subint):
    '''polarization merge'''
    subint_start, subint_end, chan_start, chan_end = bounds
    chan_num = int(chan_end - chan_start)
    if len(data.shape) == 5:
        NSUBINT, NSBLK, NPOL, NCHAN, e = data.shape
        # merge = np.zeros((NSUBINT, NSBLK, NCHAN, NPOL))
        if NPOL > 1:
            pol0 = data[subint_start:subint_end, :, 0,
                        chan_start:chan_end, :].squeeze().reshape((-1, chan_num))
            pol1 = data[subint_start:subint_end, :, 1,
                        chan_start:chan_end, :].squeeze().reshape((-1, chan_num))
            scale = np.mean(pol0) / np.mean(pol1)
            merge = (pol0 + scale * pol1) / 2.
            print(merge.shape)
        else:
            merge = data[subint_start:subint_end, :, 0,
                        chan_start:chan_end, :].squeeze().reshape(
                            (-1, chan_num)).astype(np.float64)
        print (f'merge.shape = {merge.shape}')
    elif len(data.shape) == 2:
        # merge = np.zeros((data.shape[0], data.shape[1]))
        merge  = data.reshape((data.shape[0],samp_per_subint,data.shape[1]//samp_per_subint))
        merge  = merge[subint_start:subint_end,:,chan_start:chan_end].squeeze().reshape((-1,chan_num)).astype(np.float64)        
    return merge


# Create a gaussian function
def func(x, p):
    a, b, c, d = p
    return a * np.exp(-(x - b) ** 2 / (2 * c ** 2)) + d


# get the residual
def residuals(p, y, x):
    return y - func(x, p)


# Create a gaussian1 function
def gauss(x, a, b, c, d):
    return a * np.exp(-(x - b) ** 2 / (2 * c ** 2)) + d


def points2ms(points, tsamp, tdownsamp):
    ''' convert points to ms'''
    ms = points*tsamp*tdownsamp*1000
    return ms

# Create a powerParabola function
def powerParabola(x, k, a, b):
    val = k * (x / 1250.) ** (a + b * np.log10(x / 1250.))
    return val
    
args = get_args()
toa = args.toa
tboxwindow = args.window
startf = args.startfreq
endf = args.endfreq
Tdownsamp = args.tdsamp
Fdownsamp = args.fdsamp
DM = args.dm
burstID = args.burstID
filename = args.file
basebandStd = args.basebandStd

#astropy
hdulist = fits.open(filename)
hdu0,hdu1 = hdulist
hdr0,hdr1 = hdu0.header,hdu1.header
data1 = hdu1.data['DATA']
#Read the FITS file
if filename[0] == 'c':#combine
    file_num = int(filename.split('_')[-1].split('to')[0])
else:
    file_num = int(filename.split('.fits')[0][-4:])
    
fchannel = hdu1.data['DAT_FREQ'][0]
toa_corrected = toa - 4148808.0 * DM * (
        1. / (fchannel[-1]) ** 2 - 1. / (endf) ** 2) / 1000.  # correct toa of fchannel[-1]
fch1 = fchannel[0]
obsfreq = hdr0['OBSFREQ']
obsnchan = hdr0['OBSNCHAN']
obsbw = hdr0['OBSBW']
fmin = obsfreq - obsbw / 2.
fmax = obsfreq + obsbw / 2.
nf = obsnchan
df = hdr1['CHAN_BW']
tsamp = hdr1['TBIN']
nsubint = hdr1['NAXIS2']
samppersubint = int(hdr1['NSBLK'])
nsamp = nsubint * samppersubint
tfile = tsamp * samppersubint * nsubint # not suitable for the last file
sourename = hdr0['SRC_NAME']
ra = hdr0['RA']
dec = hdr0['DEC']
subintoffset = hdr1['NSUBOFFS']

offsetCH = int(0.5 * (endf - startf) / df / Fdownsamp)
centralCH = int(((endf + startf) / 2. - fch1) / df)
startfreq = centralCH - offsetCH * Fdownsamp
endfreq = centralCH + offsetCH * Fdownsamp
numChannel = int(endfreq - startfreq)
sampperbox = np.ceil(int(tboxwindow / 1000. / tsamp) / samppersubint).astype(int) *samppersubint #an update compared with Wang's code
subint_start = int((toa_corrected / tsamp )/ samppersubint) 
startn = subint_start - sampperbox // samppersubint

if startn < 0:
    startn=int(toa/tsamp/samppersubint)
    print('Warning: The window goes beyond the beginning of the fits file.')
dytime = 4148808.0 * DM * (1. / (startf) ** 2 - 1. / (endf) ** 2) / 1000.
dyendf = 4148808.0 * DM * (1. / (endf) ** 2) / 1000.
endn = int(dytime / tsamp / samppersubint + int(tboxwindow/tsamp/1000/samppersubint)) + startn
subint_end = np.ceil(((toa_corrected + dytime)/ tsamp + sampperbox)/ samppersubint).astype(int) + 1
endn = subint_end
if endn > nsubint:
    endn = nsubint
    print('Warning: The window goes beyond the end of the fits file.')

# half-width of sampling window (unit: second)
if numChannel % Fdownsamp != 0:
    print( '\n', '# Error! The input of "endchan(', endfreq, ') - startchan(', startfreq, ')" not be divided by "FDownsamp="', Fdownsamp, '\n')
    sys.exit()

mjdstart = "%.11f" % (Decimal(hdr0['STT_IMJD']) + Decimal(
    (hdr0['STT_SMJD'] + hdr0['STT_OFFS'] + toa_corrected) / secperday))
fchannel_corrected = np.linspace(startf, endf, numChannel)  # correct fchannel

# Transfer Fits header MJD --> UTC time
Starttime = float(mjdstart)
t_header = Time(Starttime, format='mjd', scale='utc')
tmp_t_header = str(t_header.datetime).split('.')
if tmp_t_header.__len__() == 1:
    tmp_t_header[0] = tmp_t_header[0] + '.000001'
else:
    tmp_t_header[0] = tmp_t_header[0] + '.' + tmp_t_header[1]
    
Starttime_utc = datetime.strptime(tmp_t_header[0], "%Y-%m-%d %H:%M:%S.%f")
Starttime_BJ = Starttime_utc + dt.timedelta(hours=8)
nbits = hdr0['BITPIX']
dtype = ''
print( '\n', '--------------------------------------')
print( 'CentralFreq= %s MHz, nchan= %d, bw= %s MHz, Fstart= %s MHz, df= %s MHz, dt= %s sec' % (
    obsfreq, obsnchan, obsbw, fch1, df, tsamp))
print( 'Pulse (ddm, t=0s) MJD =', mjdstart)
print( 'UT time =', Starttime_utc, ', BJ time =', Starttime_BJ)
print( 'data.shape =', data1.shape)
print( 'TDownsampling rate =', Tdownsamp)
print( 'FDownsampling rate =', Fdownsamp)

##rfi removal
##############Wavelet###############
#rfifile = os.path.splitext(filename)[0] + '_rfifind.npy'
#rfimask = np.load(rfifile,allow_pickle=True)
#for subint,maskchannel in enumerate(rfimask[startn:endn]):
#    data1[startn+subint,:,:,maskchannel,:] = 0
    
#Downsamp and deRFI    
bounds = [startn, endn, startfreq, endfreq]
dataI = polarization_merge(data1, bounds, samppersubint)
l, m = dataI.shape
(data_dedms, delay_second) = dedisperse(dataI, DM, fchannel_corrected, tsamp)
data = data_dedms.reshape(l, int(m / Fdownsamp), Fdownsamp).sum(axis=-1)
data = data.reshape(int(l / Tdownsamp), Tdownsamp, int(m / Fdownsamp)).sum(axis=1)
dataRaw = dataI.reshape(l, int(m / Fdownsamp), Fdownsamp).sum(axis=-1)
dataRaw = dataRaw.reshape(int(l / Tdownsamp), Tdownsamp, int(m / Fdownsamp)).sum(axis=1)
print( 'Freq window =', startf, '-', endf, 'MHz')
print( 'Time window =', round(toa_corrected,4), '+/-', sampperbox * tsamp, 'sec')
print( 'De-dispersion =', DM, 'pc/cc')
print( 'Dispersion time delay =', round(delay_second,4), 'sec')
print( dataI.shape, '-->', data.shape)




# RFI removal

#############Baseband###############
#baseline_dataraw = np.sum(dataRaw, axis=0)
#data_bandpass = baseline_dataraw / np.max(baseline_dataraw)
#Maskchannel = np.argwhere(data_bandpass >= basebandStd * np.std(data_bandpass) + np.mean(data_bandpass))

mask = RFI_mask(dataI, method='fft', threshold=basebandStd)
Maskchannel = np.unique(mask//Fdownsamp)

#print( 'RFI zapped = ', "%.1f" % (RFIzap) + '% ,', basebandStd, 'sigma threshold')


# # Calculating the elimination ratio
# RFIzap = mask.count(True) / nchan * 100.
RFIzap = len(Maskchannel) / float(dataRaw.shape[1]) * 100.
print( 'RFI zapped = ', "%.1f" % (RFIzap) + '%')
data = np.ma.masked_array(data)
for ii in range(len(Maskchannel)):
    data[:, Maskchannel[ii]] = 0


#Save the data slice
#Pulse extraction
SPcutWid = (int(np.ceil(toa_corrected / tsamp / samppersubint) + sampperbox // samppersubint - startn) * samppersubint // Tdownsamp)
ddmPulse = data[0:SPcutWid,:]
date = str(Starttime_BJ.date()).replace('-','')
SPfilename = f'{date}_{str(file_num).zfill(4)}_toa{str(round(toa,4))}s_subint{str(int(sampperbox // samppersubint)*2)}_Td{Tdownsamp}_Fd{Fdownsamp}_DM{str(DM)}_B{burstID.zfill(5)}.npy'
np.save(SPfilename, ddmPulse)
