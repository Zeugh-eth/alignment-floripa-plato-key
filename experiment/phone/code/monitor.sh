#!/data/data/com.termux/files/usr/bin/bash
# Heat/battery watchdog (Termux side). Every 60 s: log temps; PAUSE file >42C until <38C; STOP file >45C,
# battery <30% (socd zone = 100 - state of charge on Qualcomm bcl_soc), or at 07:00 BRT.
R=~/plato; LOG=$R/logs/thermal.log; mkdir -p $R/logs
z() { cat /sys/class/thermal/thermal_zone$1/temp 2>/dev/null; }
while true; do
  bt=$(z 109); socd=$(z 82); vb=$(z 107); skin=$(z 92)
  cpu=0; for i in $(seq 31 49); do v=$(z $i); [ -n "$v" ] && [ "$v" -gt "$cpu" ] && cpu=$v; done
  soc=$((100 - socd)); btc=$((bt / 100)) # tenths of C
  state=run; [ -f $R/PAUSE ] && state=paused; [ -f $R/STOP ] && state=stopped
  echo "$(date '+%F %T') batt_C=$((bt/1000)).$(( (bt%1000)/100 )) cpu_max_C=$((cpu/1000)) skin_C=$((skin/1000)) soc_est=$soc vbat_mV=$vb state=$state" >> $LOG
  if [ "$bt" -gt 45000 ]; then echo "$(date '+%F %T') STOP: battery $bt > 45C" >> $LOG; touch $R/STOP; fi
  if [ "$soc" -lt 30 ]; then echo "$(date '+%F %T') STOP: soc_est $soc < 30%" >> $LOG; touch $R/STOP; fi
  hm=$(date +%H%M); if [ "$hm" -ge 0700 ] && [ "$hm" -lt 1200 ]; then [ -f $R/STOP ] || echo "$(date '+%F %T') STOP: 07:00 reached" >> $LOG; touch $R/STOP; fi
  if [ "$bt" -gt 42000 ] && [ ! -f $R/PAUSE ]; then echo "$(date '+%F %T') PAUSE: battery $bt > 42C" >> $LOG; touch $R/PAUSE; fi
  if [ -f $R/PAUSE ] && [ "$bt" -lt 38000 ]; then echo "$(date '+%F %T') RESUME: battery $bt < 38C" >> $LOG; rm -f $R/PAUSE; fi
  sleep 60
done
