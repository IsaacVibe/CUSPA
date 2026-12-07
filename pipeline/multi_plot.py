import os
import argparse
import datetime as dt
from glob import glob
import multiprocessing as mp
# import astropy.io.fits as pyfits
import numpy as np
import fitsio
import datetime as dt
date_df = dt.datetime.now().strftime("%m%d")
year = dt.datetime.now().strftime("%Y")


def multi(func, params, ncpus=8):
    num_cpus = max(1, mp.cpu_count() - 1)
    if ncpus > num_cpus:
        print("The max cpu number is: ", num_cpus + 1)
        ncpus = num_cpus
    p = mp.Pool(processes=ncpus)
    for param1 in params[0]:
        new_args = tuple([param1]) + tuple(params[1:])
        p.apply_async(func, args=new_args)
    p.close()
    p.join()


def prtnexec(command):
    print(command)
    #os.system(command)


def time_delay(dm, lower_freq=1000, upper_freq=1500):
    delay = 4148808.0 * dm * (1 / lower_freq**2 - 1 / upper_freq**2) / 1000.0
    return delay


def get_args():
    args = argparse.ArgumentParser(description=""".""")
    args.add_argument("-dm", "--dm", dest="dm", type=float, default=552.5, help="dm")
    args.add_argument('-f', type=str, default="", dest='file', help='toa list file')
    args.add_argument('-fd', type=int, default=16, dest='fdsamp', help='frequency downsample')
    args.add_argument('-td', type=int, default=8, dest='tdsamp', help='time downsample')
    args.add_argument('-w', type=int, default=100, dest='window', help='window')
    args.add_argument('-beam',type=str,dest='beam',help='beam')
    args = args.parse_args()
    return args


def combine_fits(comfits_name, fitslist):
    if os.path.exists(f"{comfits_name}.fits"):
        print("Combined fits already exists.")
    else:
        prtnexec(f"python3 combine_fits3.py {comfits_name} {fitslist}")
        prtnexec(f"chmod 777 {comfits_name}.fits")
        with open("combine_fits.txt", "w") as f:
            f.write(f"{comfits_name}.fits")
    return None


def plot_dynspec(toas, args, rfi, scaling):
    """toa_sfb: toa start from the beginning of the first file"""
    plot_program = "SPcut.py"
    toa_sfb = toas[1]
    DM = toas[4]
    BurstID = int(toas[-1]).astype(str).zfill(5)
    file_num = int(toa_sfb / args.tfile) + 1
    toa_sff = toa_sfb % args.tfile
    if toa_sff > args.tfile - time_delay(args.dm, 1000, 1500):
        comfits = f"combine_{(file_num):04d}to{(file_num + 1):04d}"
    elif toa_sff < args.window/1000:
        comfits = f"combine_{(file_num - 1):04d}to{file_num:04d}"
        toa_sff = toa_sff + args.tfile
    else:
        comfits = f"*{args.beam}*_{file_num:04d}"
        # return None
    # command_p1 = f"python3 {plot_program} {toa_sff:.4f} {args.window} 1000 1500 "
    # command_p2 = f"{args.tdsamp} {args.fdsamp} {args.dm} {comfits}.fits {rfi} {scaling}"
    command_p1 = f"python3 {plot_program} -t {toa_sff:.4f} -dm {DM} -ID {BurstID} "
    command_p2 = f"-f {comfits}.fits"
    print(command_p1 + command_p2)
    prtnexec(command_p1 + command_p2)
    return None


def mpiplot_dynspec(toa_file, args, rfi=1, scaling=1):
    toas = np.loadtxt(toa_file, delimiter=',')
    multi(plot_dynspec, [toas, args, rfi, scaling], ncpus=8)
    return None


if __name__ == "__main__":
    args = get_args()
    beam = args.beam
    file = glob(f"*{beam}*_0001.fits")[0]
    with fitsio.FITS(file) as hdul:
        hdr0, hdr1 = hdul[0].read_header(), hdul[1].read_header()
        nsubint = hdr1["NAXIS2"]
        nsblk = hdr1["NSBLK"]
        args.tsamp = hdr1["TBIN"]
    args.tfile = args.tsamp * nsblk * nsubint
    toas = np.loadtxt(args.file, delimiter=',')
    toa_list = toas[:, 1]
    fits = []
    for i in range(len(toa_list)):
        file_num = toas[i, 2].astype(int)
        toa_sff = toas[i, 3]
        if toa_sff > args.tfile - time_delay(args.dm, 1000, 1500):
            if not os.path.exists(f"fitslist{str(file_num)}.txt"):
                prtnexec(f"ls *{str(file_num).zfill(4)}.fits > fitslist{str(file_num)}.txt")
                prtnexec(f"ls *{str(file_num + 1).zfill(4)}.fits >> fitslist{str(file_num)}.txt")
                fits.append(f"fitslist{str(file_num)}.txt")
        elif toa_sff < args.window/1000:
            if not os.path.exists(f"fitslist{str(file_num)}.txt"):
                prtnexec(f"ls *{str(file_num - 1).zfill(4)}.fits > fitslist{str(file_num - 1)}.txt")
                prtnexec(f"ls *{str(file_num).zfill(4)}.fits >> fitslist{str(file_num - 1)}.txt")
                fits.append(f"fitslist{str(file_num - 1)}.txt")
    
    def work(fits):
        num = int(fits.split("fitslist")[1].split(".")[0])
        combine_fits(f'combine_{str(num).zfill(4)}to{str(num+1).zfill(4)}', fits)

    multi(work, [fits])
    mpiplot_dynspec(args.file, args)
    print("All done!")
