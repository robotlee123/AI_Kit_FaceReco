from serial import Serial
from pynmeagps import NMEAReader

while True:
    with Serial('/dev/ttyAMA0', 115200, timeout=3) as stream:
        nmr = NMEAReader(stream)
        raw_data, parsed_data = nmr.read()
        if parsed_data is not None:
            # print(parsed_data)
            print(parsed_data.lat, parsed_data.lon)