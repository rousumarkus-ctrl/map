import pandas as pd
import numpy as np
import streamlit as st
from scipy.signal import butter, filtfilt

accel = pd.read_csv("https://raw.githubusercontent.com/rousumarkus-ctrl/map/refs/heads/main/edited%20accel.csv",sep="\t")
gps = pd.read_csv("https://raw.githubusercontent.com/rousumarkus-ctrl/map/refs/heads/main/edited.csv",sep="\t")

def haversine(lat1,lon1,lat2,lon2,radius=6371000):
  np.radians(lat1)
  phi1, phi2 = np.radians(lat1), np.radians(lat2)
  dphi = np.radians(lat2 - lat1)
  dlambda = np.radians(lon2 - lon1)
  a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
  return 2 * radius * np.arcsin(np.sqrt(a))

def buffer_lowpass_filter(data,cutoff,fs,nyq,order):
  normal_cutoff = cutoff/nyq
  b,a = butter(order,normal_cutoff,btype="low",analog=False)
  y = filtfilt(b,a,data)
  return y

trail = gps[["lat","lon"]]
dists = haversine(gps['lat'].values[:-1],gps['lon'].values[:-1], gps['lat'].values[1:], gps['lon'].values[1:])
totalDist = dists.sum()
totalGPSTime = gps["Time (s)"].max() - gps["Time (s)"].min()
speed = totalDist/totalGPSTime

signal = accel["Linear Acceleration y (m/s^2)"]
time = accel["Time (s)"]
samples = len(signal)
totalTime = np.max(time)-np.min(time)
sampleFreq = samples/totalTime
nyq = sampleFreq/2
order = 3
cutoff = 1/0.4
timeDelta = totalTime/samples
fourier = np.fft.fft(signal,samples)
psd = np.real(fourier*np.conj(fourier))/samples
freq = np.fft.fftfreq(samples,timeDelta)
L = np.arange(1,int(samples/2))
f_max = freq[L][psd[L] == np.max(psd[L])][0]
steps = f_max*totalTime

centered = signal - np.mean(signal)
filtered = buffer_lowpass_filter(centered,cutoff,sampleFreq,nyq, order)
filterData = pd.DataFrame({"Y":filtered})
diffData = filterData.diff()

psdData = pd.DataFrame({"Power": psd[L]}, index=pd.Index(freq[L], name="Frequency (Hz)"))

peaks = 0
zeros = 0
for i in range(samples-1):
  if(diffData["Y"][i]/diffData["Y"][i+1]<0):
    peaks+=1
  if(filterData["Y"][i]/filterData["Y"][i+1]<0):
    zeros+=1
    

st.title("Trip")
st.write("Average speed:", speed,"m/s")
st.write("Total distance:",totalDist,"m")
st.write("Steps from fourier:",steps)
st.write("Steps from filtered zeroes:",zeros/2)
st.write("Step length:",totalDist/(zeros/2),"m")
st.title("Map:")
st.map(trail,size=1)
st.title("Power spectral density:")
st.line_chart(psdData)
st.title("Filtered y component:")
st.line_chart(filterData)


