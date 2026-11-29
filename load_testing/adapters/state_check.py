#!/usr/bin/env python3
"""Read-only, unambiguous, count-checked semantic fixture fingerprint for v1.0 MySQL.
No raw fixture rows or credentials are persisted or printed. Adapt the explicit
field allowlist only against the running schema; missing tables/columns fail.
"""
import base64, collections, hashlib, json, subprocess, sys

TRIP=('id','route_id','start_station_name','stations_name','terminal_station_name','start_time','end_time','train_type_name','number','type')
ORDER=('id','account_id','train_number','travel_date','travel_time','coach_number','seat_class','seat_number','from_station','to_station','status','price')
# Stable fixture only. contacts/orders/orders_other are the load's *output* (the
# business profile creates orders/contacts every probe), so they cannot be part of
# a per-probe stability hash without deleting records (forbidden). They are still
# captured as audit counts (VOLATILE) but excluded from fixture_state_sha256.
FIELDS={
    'auth_user':('user_id','user_name'), 'user':('user_id','user_name','gender','document_type'),
    'user_roles':('user_id','roles'), 'train_type':('id','name','average_speed','economy_class','confort_class'),
    'route':('id','start_station','end_station'), 'station':('id','name'),
    'trip':TRIP, 'trip2':TRIP, 'price_config':('id','route_id','train_type','basic_price_rate','first_class_price_rate'),
    'route_stations':('route_id','stations','stations_order'),
}
VOLATILE=('contacts','orders','orders_other')


def query():
    sql=['SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ;', 'START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY;']
    for table,fields in sorted(FIELDS.items()):
        sql.append(f"SELECT JSON_ARRAY('count','{table}',COUNT(*)) FROM `{table}`;")
        columns=','.join('`'+c+'`' for c in fields)
        sql.append(f"SELECT JSON_ARRAY('row','{table}',{columns}) FROM `{table}`;")
    for table in VOLATILE:
        sql.append(f"SELECT JSON_ARRAY('count','{table}',COUNT(*)) FROM `{table}`;")
    sql+=['COMMIT;',"SELECT JSON_ARRAY('end');"]
    return '\n'.join(sql)+'\n'


def fingerprint(lines):
    counts={}; rows=collections.defaultdict(list); volatile={}; end=False
    for line in lines:
        if end: raise ValueError('unexpected state output after end')
        item=json.loads(line)
        if item==['end']: end=True;continue
        if not isinstance(item,list) or len(item)<3 or item[1] not in FIELDS and item[1] not in VOLATILE: raise ValueError('invalid state output')
        kind,table,*values=item
        if kind=='count':
            if table in counts or len(values)!=1 or type(values[0]) is not int or values[0]<0: raise ValueError('invalid state count')
            counts[table]=values[0]
            if table in VOLATILE: volatile[table]=values[0]
        elif kind=='row':
            if table not in counts or len(values)!=len(FIELDS[table]): raise ValueError('invalid state row')
            # JSON array preserves field boundaries and NULL; hash per row,
            # then sort hashes to make ordering and duplicate counts explicit.
            rows[table].append(hashlib.sha256(json.dumps(values,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest())
        else: raise ValueError('unknown state record')
    if not end or not set(FIELDS)<=set(counts) or not set(counts)<=set(FIELDS)|set(VOLATILE) or any(len(rows[t])!=n for t,n in counts.items() if t in FIELDS): raise ValueError('incomplete fixture scan')
    digest=hashlib.sha256(json.dumps({t:{'count':counts[t],'fields':FIELDS[t],'rows':sorted(rows[t])} for t in sorted(FIELDS)},separators=(',',':')).encode()).hexdigest()
    return {'state_verified':True,'fixture_state_sha256':digest,'table_count':len(FIELDS),'rows_total':sum(counts[t] for t in FIELDS),'volatile_counts':{t:volatile.get(t,0) for t in VOLATILE},'fingerprint_version':'json_rows_stable_v1'}


def main():
    ns=sys.argv[1] if len(sys.argv)>1 else 'train-ticket'
    try:
        raw=subprocess.check_output(['kubectl','-n',ns,'get','secret','ts-mysql-secret','-o','jsonpath={.data.MYSQL_ROOT_PASSWORD}'],timeout=45,stderr=subprocess.DEVNULL)
        password=base64.b64decode(raw,validate=True)
        if not password or any(x in password for x in (b'\n',b'\r',b'\x00')): raise ValueError('invalid DB credential')
        # Password is passed on stdin, not interpolated into the shell command
        # or printed in kubectl arguments. MySQL reads the remaining SQL stdin.
        cmd=['kubectl','-n',ns,'exec','-i','ts-mysql-0','-c','mysql','--','sh','-c','IFS= read -r MYSQL_PWD || exit 1; export MYSQL_PWD; exec mysql -uroot ts --batch --raw --skip-column-names']
        out=subprocess.check_output(cmd,input=password+b'\n'+query().encode(),stderr=subprocess.DEVNULL,timeout=180)
        print(json.dumps(fingerprint(out.decode().splitlines()),allow_nan=False));return 0
    except Exception as exc:
        # Do not print subprocess arguments, SQL output, or underlying DB errors.
        print(json.dumps({'state_verified':False,'error_class':type(exc).__name__}));return 1

if __name__=='__main__':raise SystemExit(main())
