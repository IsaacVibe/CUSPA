import sys
import numpy as np
import fitsio
import os
import datetime

# import sys
##############################################################
# 20161008 adapted from cut_FASTpsrfits_freq_time_splitpol.py
#          output 2 pol and pol averaged data
# 20161009 dimension of DAT_OFFS changed from chnum*2 to chnum
#          format of DAT_OFFS changed from dataformat3 to dataformat2
#          size(float_data)/nline/nchan/npol=nsblk
##############################################################

if len(sys.argv) < 3:
    print("too few inputs!")
    print("example:")
    print("python combine_fits.py root fitslist.txt")
    sys.exit()
else:
    print("input seems OK")

print("record start time:")
starttime = datetime.datetime.now()
print(starttime)

fileroot = sys.argv[1]
fitslist = sys.argv[2]

# u19700101=62135683200.0

# ==============================================================
with open(fitslist) as f:
    lines = f.readlines()
    lines = [line.strip() for line in lines]
linenum = 0
nfile = len(lines)
print("remove old datafile")
outname = fileroot + ".fits"
rmcomm1 = "rm -f " + outname
os.system(rmcomm1)
print("write new datafile")
os.system(f"cp {lines[0]} {outname}")
os.system(f"chmod 777 {outname}")
ilinenum = 0
ifile = 1

for filename in lines:
    hdulist = fitsio.FITS(filename)
    hdu0, hdu1 = hdulist
    header0 = hdu0.read_header()
    header1 = hdu1.read_header()
    stt_smjd = header0["STT_SMJD"]
    stt_offs = header0["STT_OFFS"]
    nsuboffs = header1["NSUBOFFS"]
    nsblk = header1["NSBLK"]
    tbin = header1["TBIN"]
    chan_bw = header1["CHAN_BW"]
    nline = header1["NAXIS2"]
    nsuboffs = 0  # set for DSPSR, 181012
    reftime = stt_smjd + stt_offs
    print("NSBLK: ", nsblk, "sample time(s): ", tbin, "channel width(MHz): ", chan_bw)
    data = hdulist[1][:]
    if ifile == 1:
        reftime = stt_smjd + stt_offs
        fitsout = fitsio.FITS(outname, "rw")
        fitsout[0].write_key("FITSTYPE", "PSRFITS")
        fitsout[0].write_key("OBSERVER", "FAST_TEAM")
        fitsout[0].write_key("PROJID", "ZD2023_5")
        fitsout[0].write_key("TELESCOP", "FAST")
        fitsout[0].write_key("FRONTEND", "19BEAM")
        fitsout[0].write_key("NRCVR", 1)
        fitsout[0].write_key("CHAN_DM", 0.0)
        fitsout[0].write_key("SRC_NAME", "FRB121102")
        fitsout[0].write_key("RA", "05:31:58.7")
        fitsout[0].write_key("DEC", "+33:08:52.5")
        fitsout[1].write_key("NBIN", 1)
    else:
        offs_sub = data["OFFS_SUB"]
        data["OFFS_SUB"] = offs_sub + (stt_smjd + stt_offs) - reftime
        fitsout[-1].append(data)
    print(f"Progress: {ifile}/{nfile} {filename}")
    ilinenum = ilinenum + nline
    ifile = ifile + 1
fitsout.update_hdu_list(rebuild=False)
hdr1 = fitsout[1].read_header()
nsub = hdr1["NAXIS2"]
tbin = hdr1["TBIN"]
tsub = hdr1["NSBLK"] * tbin
offs_sub = np.arange(nsub)*tsub + tsub/2
# print(offs_sub)
fitsout[1].write_column('OFFS_SUB', offs_sub)
fitsout.close()
print("-" * 80)
print(" " * 36 + "Finished!" + " " * 36)
endtime = datetime.datetime.now()
print("START:", starttime)
print("END:", endtime)
duration = endtime - starttime
print("DURATION:", duration.seconds, " sec")
