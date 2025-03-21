import datetime
import json
# Date(year,month,day,hours,minutes,seconds,ms)
x = datetime.datetime.now()
year = x.strftime("%Y")
month = x.strftime("%m")
day = x.strftime("%d")
hours = x.strftime("%H")
minutes = x.strftime("%M")
seconds = x.strftime("%S")
ms = x.strftime("%f")
date = {
    "year": year,
    "month": month,
    "day": day,
    "hours": hours,
    "minutes": minutes,
    "seconds": seconds,
    "ms": ms
}
date = json.dumps(date)
print(date)
