import pigpio
import time
import math
import threading
import curses
import socket, json
import argparse

#################### Pins ####################
SERVO_BLUE_PIN  = 12   # BCM
SERVO_GREEN_PIN = 13   # BCM

#################### Servo setup ####################
SERVO_FREQ_HZ = 50
SERVO_MIN_US  = 500
SERVO_MAX_US  = 2400

#################### Angles ####################
ANGLE_MIN = 0
ANGLE_MAX = 180

GREEN_START = 140
GREEN_END   = 80
BLUE_START  = 50
BLUE_END    = 80

BLUE_BOOT  = 50
GREEN_BOOT = 140

angleBlue  = BLUE_BOOT
angleGreen = GREEN_BOOT

STEP_DELAY = 0.1  # seconds per degree

# Game state
abortGame   = False
gameRunning = False
gameThread  = None

# Networking
UDP_PORT = 6000
udpThread = None

state_lock = threading.Lock()

#################### pigpio ####################
pi = pigpio.pi()
if not pi.connected:
    print("ERROR: pigpio not running (did you `sudo systemctl start pigpiod`?)")
    raise SystemExit

pi.set_PWM_frequency(SERVO_BLUE_PIN, SERVO_FREQ_HZ)
pi.set_PWM_frequency(SERVO_GREEN_PIN, SERVO_FREQ_HZ)

#################### Servo helpers ####################
def angle_to_us(angle):
    angle = max(ANGLE_MIN, min(ANGLE_MAX, angle))
    return int(SERVO_MIN_US + (angle / 180.0) * (SERVO_MAX_US - SERVO_MIN_US))

def write_servo(pin, angle):
    with state_lock:
        pulse = angle_to_us(angle)
        pi.set_servo_pulsewidth(pin, pulse)

def attach_servos():
    global angleBlue, angleGreen
    write_servo(SERVO_BLUE_PIN,  angleBlue)
    write_servo(SERVO_GREEN_PIN, angleGreen)

def printAngles(stdscr=None):
    with state_lock:
        msg = f"Blue={angleBlue}°, Green={angleGreen}°"
    if stdscr is None:
        print(msg)
    else:
        stdscr.addstr(1, 0, " " * 40)
        stdscr.addstr(1, 0, msg)
        stdscr.refresh()

#################### Constraints & motion ####################
def clamp_green(desired):
    with state_lock:
        b = angleBlue
    if b >= 120:
        return max(5, min(80, desired))
    else:
        return max(10, min(70, desired))

def move_smooth(pin, ref_name, target):
    global angleBlue, angleGreen, abortGame

    target = max(ANGLE_MIN, min(ANGLE_MAX, target))
    with state_lock:
        current = angleBlue if ref_name == "blue" else angleGreen

    if current == target:
        return

    step = 1 if current < target else -1

    while current != target and not abortGame:
        current += step

        if ref_name == "green":
            current = clamp_green(current)

        write_servo(pin, current)

        with state_lock:
            if ref_name == "blue":
                angleBlue = current
            else:
                angleGreen = current

        time.sleep(STEP_DELAY)

def move_green_smooth(target):
    move_smooth(SERVO_GREEN_PIN, "green", clamp_green(target))

def sync_move(green_target, blue_target):
    global angleBlue, angleGreen, abortGame

    green_target = clamp_green(green_target)
    blue_target  = max(ANGLE_MIN, min(ANGLE_MAX, blue_target))

    with state_lock:
        start_g = angleGreen
        start_b = angleBlue

    steps = max(abs(green_target - start_g), abs(blue_target - start_b))
    if steps == 0:
        return

    for i in range(1, steps + 1):
        if abortGame:
            return

        frac = i / steps

        new_blue = int(round(start_b + (blue_target - start_b) * frac))
        new_green_raw = int(round(start_g + (green_target - start_g) * frac))
        new_green = clamp_green(new_green_raw)

        with state_lock:
            angleBlue = new_blue
            angleGreen = new_green

        write_servo(SERVO_BLUE_PIN, new_blue)
        write_servo(SERVO_GREEN_PIN, new_green)

        time.sleep(STEP_DELAY)

#################### Game logic ####################
def run_game_cycle():
    global abortGame

    move_green_smooth(GREEN_START)
    if abortGame: return

    move_smooth(SERVO_BLUE_PIN, "blue", BLUE_START)
    if abortGame: return

    move_green_smooth(GREEN_END)
    if abortGame: return

    move_green_smooth(GREEN_START)
    if abortGame: return

    # Blue alone: jump between 160 and 80
    if not abortGame:
        write_servo(SERVO_BLUE_PIN, BLUE_END)
        time.sleep(0.3)
    if not abortGame:
        write_servo(SERVO_BLUE_PIN, BLUE_START)
        time.sleep(0.3)

    sync_move(GREEN_END, BLUE_END)
    if abortGame: return

    sync_move(GREEN_START, BLUE_START)
    if abortGame: return

def game_loop():
    global abortGame, gameRunning
    while gameRunning and not abortGame:
        run_game_cycle()
    gameRunning = False  # ensure flag sync


#################### Keyboard “virtual buttons” ####################
def press_blue_plus(step=10):
    global angleBlue
    angleBlue = min(ANGLE_MAX, angleBlue + step)
    write_servo(SERVO_BLUE_PIN, angleBlue)

def press_blue_minus(step=10):
    global angleBlue
    angleBlue = max(ANGLE_MIN, angleBlue - step)
    write_servo(SERVO_BLUE_PIN, angleBlue)

def press_green_plus(step=10):
    global angleGreen
    angleGreen = min(ANGLE_MAX, angleGreen + step)
    write_servo(SERVO_GREEN_PIN, angleGreen)

def press_green_minus(step=10):
    global angleGreen
    angleGreen = max(ANGLE_MIN, angleGreen - step)
    write_servo(SERVO_GREEN_PIN, angleGreen)

def toggle_game(stdscr=None, requested_state=None):
    """requested_state: True=start, False=stop, None=toggle"""
    global gameRunning, abortGame, gameThread
    start = (not gameRunning) if requested_state is None else bool(requested_state)
    if start:
        abortGame = False
        gameRunning = True
        gameThread = threading.Thread(target=game_loop, daemon=True)
        gameThread.start()
        if stdscr: stdscr.addstr(3, 0, "Game: RUNNING      ")
    else:
        abortGame = True
        gameRunning = False
        if stdscr: stdscr.addstr(3, 0, "Game: STOP REQUEST ")
    if stdscr: stdscr.refresh()

#################### UDP control ####################
def status_dict():
    with state_lock:
        return {
            "blue": angleBlue,
            "green": angleGreen,
            "gameRunning": gameRunning,
            "abortGame": abortGame,
            "step_delay": STEP_DELAY
        }

def handle_cmd(cmd: dict):
    global angleBlue, angleGreen, STEP_DELAY, abortGame, gameRunning

    # Any external motion cancels the game loop to avoid conflicts
    def cancel_game_if_running():
        global gameRunning, abortGame
        if gameRunning:
            abortGame = True
            gameRunning = False
            time.sleep(0.05)

    ctype = cmd.get("cmd", "").lower()

    if ctype == "status":
        return {"ok": True, "status": status_dict()}

    if ctype == "home":
        cancel_game_if_running()
        with state_lock:
            angleBlue, angleGreen = BLUE_BOOT, GREEN_BOOT
        write_servo(SERVO_BLUE_PIN, angleBlue)
        write_servo(SERVO_GREEN_PIN, angleGreen)
        return {"ok": True, "status": status_dict()}

    if ctype == "set":
        cancel_game_if_running()
        if "blue" in cmd:
            b = int(cmd["blue"])
            with state_lock: angleBlue = max(ANGLE_MIN, min(ANGLE_MAX, b))
            write_servo(SERVO_BLUE_PIN, angleBlue)
        if "green" in cmd:
            g = int(cmd["green"])
            g = clamp_green(g)
            with state_lock: angleGreen = g
            write_servo(SERVO_GREEN_PIN, angleGreen)
        return {"ok": True, "status": status_dict()}

    if ctype == "smooth":
        cancel_game_if_running()
        if "blue" in cmd:
            move_smooth(SERVO_BLUE_PIN, "blue", int(cmd["blue"]))
        if "green" in cmd:
            move_green_smooth(int(cmd["green"]))
        return {"ok": True, "status": status_dict()}

    if ctype == "sync":
        cancel_game_if_running()
        bt = int(cmd.get("blue", angleBlue))
        gt = int(cmd.get("green", angleGreen))
        sync_move(gt, bt)
        return {"ok": True, "status": status_dict()}

    if ctype == "step":
        cancel_game_if_running()
        db = int(cmd.get("blue", 0))
        dg = int(cmd.get("green", 0))
        if db:
            with state_lock:
                angleBlue = max(ANGLE_MIN, min(ANGLE_MAX, angleBlue + db))
            write_servo(SERVO_BLUE_PIN, angleBlue)
        if dg:
            with state_lock:
                angleGreen = max(ANGLE_MIN, min(ANGLE_MAX, angleGreen + dg))
            write_servo(SERVO_GREEN_PIN, angleGreen)
        return {"ok": True, "status": status_dict()}

    if ctype == "game":
        state = cmd.get("state", "").lower()
        if state in ("start", "on", "1", "true"):
            toggle_game(None, requested_state=True)
        elif state in ("stop", "off", "0", "false"):
            toggle_game(None, requested_state=False)
        else:
            toggle_game(None, requested_state=None)
        return {"ok": True, "status": status_dict()}

    if ctype == "set_step_delay":
        STEP_DELAY = float(cmd.get("value", STEP_DELAY))
        return {"ok": True, "status": status_dict()}

    return {"ok": False, "error": "unknown_cmd", "received": cmd}

def udp_server():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    print(f"[UDP] Listening on :{UDP_PORT}")
    while True:
        data, addr = sock.recvfrom(2048)
        print('Receiving Data', data, addr)
        try:
            cmd = json.loads(data.decode("utf-8"))
            resp = handle_cmd(cmd)
        except Exception as e:
            print('Error:', e)
            resp = {"ok": False, "error": str(e)}
        # best-effort reply to sender (handy for status)
        try:
            sock.sendto(json.dumps(resp).encode("utf-8"), addr)
        except Exception:
            pass

#################### Keyboard loop (curses) ####################
HELP_TEXT = "Keys: a/d=Blue -/+ , w/s=Green -/+ , g=toggle game, q=quit"

def main_curses(stdscr):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.clear()
    stdscr.addstr(0, 0, HELP_TEXT)
    stdscr.refresh()

    printAngles(stdscr)

    while True:
        try:
            c = stdscr.getch()
        except KeyboardInterrupt:
            break

        if c == -1:
            time.sleep(0.01)
            continue

        ch = chr(c) if 0 <= c < 256 else ""

        if ch == 'q':
            stdscr.addstr(4, 0, "Quitting...          ")
            stdscr.refresh()
            break
        elif ch == 'a':
            press_blue_minus(5)
        elif ch == 'd':
            press_blue_plus(5)
        elif ch == 'w':
            press_green_plus(5)
        elif ch == 's':
            press_green_minus(5)
        elif ch == 'g':
            toggle_game(stdscr)

        printAngles(stdscr)


def main():
    global udpThread, gameRunning, abortGame

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["curses", "udp"], default="curses",
                        help="curses = keyboard UI; udp = headless UDP server")
    args = parser.parse_args()
    
    # attach_servos() # set to home position
    print("Servos attached. Use keyboard OR UDP commands.")
    
    # --- UDP mode ---
    if args.mode == "udp":
        print("[MODE] UDP only (no keyboard)")
        udp_server()   # blocking call
        return

    # --- Curses mode ---
    print("[MODE] Curses keyboard UI + background UDP")
    curses.wrapper(main_curses)

    # cleanup
    abortGame = True
    gameRunning = False
    time.sleep(0.2)
    pi.set_servo_pulsewidth(SERVO_BLUE_PIN, 0)
    pi.set_servo_pulsewidth(SERVO_GREEN_PIN, 0)
    pi.stop()

''''
python servo_receiver_udp.py --mode udp # waiting for commands from the workstation
or
python servo_receiver_udp.py --mode curses # use keyboard to control the servos
'''
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pi.set_servo_pulsewidth(SERVO_BLUE_PIN, 0)
        pi.set_servo_pulsewidth(SERVO_GREEN_PIN, 0)
        pi.stop()