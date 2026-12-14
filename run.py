"""Connect to a WT901DCL / BWT901CL over BLE (no Windows pairing) and print accel + gyro.

Usage: uv run python run.py [--name WT BWT HC-06] [--address AA:BB:CC:DD:EE:FF | --last]
       [--timeout 5] [--osc-host localhost] [--osc-port 45533] [-v]

After connecting, the device address is saved to last_connected; --last reconnects
to it. Without --address or --last, shows a menu of the WT901-type devices found. Samples are sent
over OSC as one bundle: /imu/A{X,Y,Z} (accel, g), /imu/G{X,Y,Z} (gyro, deg/s) and
/imu/ang{X,Y,Z} (roll/pitch/yaw, deg). IMU values are printed
to the console only with -v.
"""

import argparse
import asyncio
from pathlib import Path

from utils.ble import find_device, stream
from utils.menu import choose_device
from utils.osc import OscSender
from utils.protocol import FrameParser, RegisterReply
from utils.settings import describe_settings

LAST_CONNECTED = Path(__file__).with_name("last_connected")


async def main(args):
    prefixes = tuple(p.upper() for p in args.name)
    if args.address:
        print(f"Scanning for {args.address}...")
        device = await find_device(prefixes, args.address, args.timeout)
    else:
        device = await choose_device(prefixes, args.timeout)
        if device is None:
            return

    parser = FrameParser()
    osc = OscSender(args.osc_host, args.osc_port)
    print(f"Sending OSC to {args.osc_host}:{args.osc_port}")
    latest = {"acc": None, "gyro": None, "angle": None}
    fresh: set[str] = set()
    replies: asyncio.Queue = asyncio.Queue()

    async def on_connected(write):
        LAST_CONNECTED.write_text(device.address + "\n")
        if args.rate:
            # WitMotion protocol: unlock, set output rate register 0x03, save
            code = {10: 0x06, 20: 0x07, 50: 0x08, 100: 0x09}[args.rate]
            for cmd in (bytes([0xFF, 0xAA, 0x69, 0x88, 0xB5]), bytes([0xFF, 0xAA, 0x03, code, 0x00]), bytes([0xFF, 0xAA, 0x00, 0x00, 0x00])):
                await write(cmd)
                await asyncio.sleep(0.15)
            print(f"Asked the sensor for {args.rate} Hz")
        try:
            info = await describe_settings(write, replies)
        except Exception as e:  # noqa: BLE001
            info = f"settings unavailable ({e})"
        print(f"Connected to {device.name} [{device.address}]")
        print(f"{info}")
        print("\n\t(Ctrl+C to quit)")

    def on_data(data: bytes):
        for s in parser.feed(data):
            if isinstance(s, RegisterReply):
                replies.put_nowait(s)
                continue
            # Some sensors send acc, gyro and angle as separate frames, so wait until
            # all three are fresh and send one bundle per cycle.
            for key in latest:
                if (value := getattr(s, key)) is not None:
                    latest[key] = value
                    fresh.add(key)
            if fresh != set(latest) or not all(latest.values()):
                continue
            fresh.clear()
            a, g, ang = latest["acc"], latest["gyro"], latest["angle"]
            osc.send(a, g, ang)
            if args.verbose:
                print(
                    f"A[g] {a[0]:+8.2f} {a[1]:+8.2f} {a[2]:+8.2f}  "
                    f"G[dps] {g[0]:+9.2f} {g[1]:+9.2f} {g[2]:+9.2f}"
                )

    await stream(device, on_data, on_connected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--name",
        nargs="+",
        default=["WT", "BWT", "HC-06"],
        help="advertised name prefixes to list (case-insensitive)",
    )
    addr = ap.add_mutually_exclusive_group()
    addr.add_argument("--address", help="BLE address (skips the menu)")
    addr.add_argument(
        "--last",
        action="store_true",
        help="use the address saved in last_connected (skips the menu)",
    )
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--rate", type=int, choices=[10, 20, 50, 100], help="set the sensor's output rate (Hz) after connecting")
    ap.add_argument("--osc-host", default="localhost")
    ap.add_argument("--osc-port", type=int, default=45531)
    ap.add_argument(
        "-v", "--verbose", action="store_true", help="print IMU values to the console"
    )
    args = ap.parse_args()
    if args.last:
        try:
            args.address = LAST_CONNECTED.read_text().strip()
        except OSError:
            ap.error(f"--last: cannot read {LAST_CONNECTED.name}; connect once first")
        if not args.address:
            ap.error(f"--last: {LAST_CONNECTED.name} is empty")
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        pass
    except (TimeoutError, ConnectionError) as e:
        raise SystemExit(str(e)) from None
