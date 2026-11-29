#!/usr/bin/env bash
# Application-state verification hook for calibration.
# Fingerprints stable experiment-relevant state: primary keys AND deterministic
# non-secret semantic fields (route/station/trip/train/price/contact/order/user
# identity). Read-heavy workload: state must stay identical across probes.
# Never hashes passwords, document numbers, emails, JWTs or volatile timestamps.
# Returns {"state_verified":bool,"fixture_state_sha256":"<64hex>"}; nonzero on failure.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
NS="${1:-train-ticket}"
POD=ts-mysql-0
PW=$(kubectl -n "$NS" get secret ts-mysql-secret -o jsonpath='{.data.MYSQL_ROOT_PASSWORD}' 2>/dev/null | base64 -d)
if [ -z "$PW" ]; then echo '{"state_verified":false,"error":"no db credential"}'; exit 1; fi
Z='00000000000000000000000000000000'
Q="SET SESSION group_concat_max_len=100000000;
SELECT 'auth_user', COALESCE(MD5(GROUP_CONCAT(user_id ORDER BY user_id)),'$Z') FROM auth_user;
SELECT 'user', COALESCE(MD5(GROUP_CONCAT(user_id ORDER BY user_id)),'$Z') FROM user;
SELECT 'user_roles', COALESCE(MD5(GROUP_CONCAT(user_id,roles ORDER BY user_id)),'$Z') FROM user_roles;
SELECT 'train_type', COALESCE(MD5(GROUP_CONCAT(id ORDER BY id)),'$Z') FROM train_type;
SELECT 'route', COALESCE(MD5(GROUP_CONCAT(id ORDER BY id)),'$Z') FROM route;
SELECT 'station', COALESCE(MD5(GROUP_CONCAT(id ORDER BY id)),'$Z') FROM station;
SELECT 'trip', COALESCE(MD5(GROUP_CONCAT(id ORDER BY id)),'$Z') FROM trip;
SELECT 'trip2', COALESCE(MD5(GROUP_CONCAT(id ORDER BY id)),'$Z') FROM trip2;
SELECT 'price_config', COALESCE(MD5(GROUP_CONCAT(id ORDER BY id)),'$Z') FROM price_config;
SELECT 'S_route', COALESCE(MD5(GROUP_CONCAT(id,start_station,end_station ORDER BY id)),'$Z') FROM route;
SELECT 'S_station', COALESCE(MD5(GROUP_CONCAT(id,name ORDER BY id)),'$Z') FROM station;
SELECT 'S_trip', COALESCE(MD5(GROUP_CONCAT(id,route_id,start_station_name,start_time,end_time,train_type_name,number,type ORDER BY id)),'$Z') FROM trip;
SELECT 'S_train_type', COALESCE(MD5(GROUP_CONCAT(id,name,average_speed,economy_class,confort_class ORDER BY id)),'$Z') FROM train_type;
SELECT 'S_price', COALESCE(MD5(GROUP_CONCAT(id,route_id,train_type,basic_price_rate,first_class_price_rate ORDER BY id)),'$Z') FROM price_config;
SELECT 'S_user', COALESCE(MD5(GROUP_CONCAT(user_id,user_name ORDER BY user_id)),'$Z') FROM user;
SELECT 'S_route_stations', COALESCE(MD5(GROUP_CONCAT(route_id,stations,stations_order ORDER BY route_id,stations_order)),'$Z') FROM route_stations;"
if ! out=$(kubectl -n "$NS" exec "$POD" -c mysql -- sh -c "mysql -uroot -p'$PW' ts -N -e \"$Q\" 2>/dev/null" 2>/dev/null); then
  echo '{"state_verified":false,"error":"db query failed"}'; exit 1
fi
rows=$(printf '%s\n' "$out" | grep -cE '^[A-Za-z0-9_]+[[:space:]]+[0-9a-f]{32}$' || true)
if [ "$rows" -ne 16 ]; then echo "{\"state_verified\":false,\"error\":\"incomplete state ($rows/16 tables)\"}"; exit 1; fi
hash=$(printf '%s' "$out" | sha256sum | cut -d' ' -f1)
printf '{"state_verified":true,"fixture_state_sha256":"%s"}\n' "$hash"