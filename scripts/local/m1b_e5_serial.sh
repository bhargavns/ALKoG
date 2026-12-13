#!/bin/bash
# Restart (8 Dec morning): the rest of M1b stage 2 seed 0, then E5 holistic and no_adults (base minimal, seed 0),
# one run at a time.  think_habit_s0 and think_habit_bonus_s0 stalled at u3050 (RAM ran out with two runs in
# parallel) and are not rerun: their u3000 battery stands.  A logger writes RAM and GPU use every 5 minutes.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
LOG=results/pick/serial_mem.log
( while true; do
    echo "$(date +%H:%M) ram_free_MB=$(powershell -NoProfile -c '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)') \
gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)MB \
py_MB=$(tasklist //FI 'IMAGENAME eq python.exe' //FO CSV //NH | awk -F'","' '{gsub(/[^0-9]/,"",$5); printf "%d ", $5/1024}')" >> $LOG
    sleep 300; done ) &
MEM=$!
for c in baseline think random_phrase samples_only bonus_only; do
  echo "M1B $c start $(date)"; $PY -m foraging.pick.run M1B --seeds 0 --only $c
done > results/pick/M1B_serial.log 2>&1
echo "E5 holistic start $(date)" > results/pick/E5_A.log
$PY -m foraging.pick.run E5 --base minimal --seeds 0 --only holistic >> results/pick/E5_A.log 2>&1
echo "E5 no_adults start $(date)" > results/pick/E5_B.log
$PY -m foraging.pick.run E5 --base minimal --seeds 0 --only no_adults >> results/pick/E5_B.log 2>&1
kill $MEM
echo "serial queue done $(date)"; grep -c Traceback results/pick/M1B_serial.log results/pick/E5_A.log results/pick/E5_B.log; true
