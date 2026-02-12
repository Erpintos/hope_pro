#!/bin/bash
CSV="$1"
N="${2:-20000}"   # filas a muestrear (default 20k)

if [ -z "$CSV" ]; then
  echo "Uso: ./inspect_metrics_fast.sh archivo.csv [N_filas]"
  exit 1
fi

METRICS=(
sqi.score01
p_ecg_ratio
clipping_pct
spectral_flatness
energia.ene01
energia.ene_pct
amplitud.val
amp_ptp_mv
ritmo.lpm
df_hz.val
rr_cv
rr_cond_entropy_01
rr_short_frac
org01
spec_coherence
morph_consistency_01
cluster_fracs__max
qrs_width_ms
qrs_confidence_adj
)

# Construye lista separada por |
LIST=$(IFS="|"; echo "${METRICS[*]}")

# Lee solo cabecera + N filas (1 pasada) y calcula stats solo para esas columnas
{ head -n 1 "$CSV"; tail -n +2 "$CSV" | head -n "$N"; } | \
awk -F',' -v want="$LIST" '
BEGIN{
  split(want, W, "|")
  for(i in W) wanted[W[i]]=1
}
NR==1{
  for(i=1;i<=NF;i++){
    h[i]=$i
    if(wanted[h[i]]) idx[h[i]]=i
  }
  for(k in wanted) if(!(k in idx)) missing[k]=1
  next
}
{
  for(k in idx){
    i=idx[k]
    v=$i
    if(v!="" && v!="NA"){
      n[k]++
      sum[k]+=v
      if(!(k in min) || v<min[k]) min[k]=v
      if(!(k in max) || v>max[k]) max[k]=v
    }
  }
}
END{
  print "MUESTRA_FILAS=" NR-1
  for(k in missing) print "MISSING_COL:", k
  for(k in idx){
    if(n[k]>0) printf("%-22s n=%d  min=%g  max=%g  mean=%g\n", k, n[k], min[k], max[k], sum[k]/n[k])
    else       printf("%-22s (sin datos)\n", k)
  }
}'