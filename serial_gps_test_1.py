import io

import pynmea2
import serial


ser = serial.Serial('/dev/ttyAMA0', 115200, timeout=5.0)
sio = io.TextIOWrapper(io.BufferedRWPair(ser, ser), encoding='utf-8', errors='ignore')



while 1:
    try:
        line = sio.readline()
        if line.startswith("$GNGGA"):
            msg = pynmea2.parse(line)
            print('----------------------------------')
            print(msg)
            print('----------------------------------')
    except serial.SerialException as e:
        print('Device error: {}'.format(e))
        break
    except pynmea2.ParseError as e:
        print('Parse error: {}'.format(e))
        continue