# Raspberry Pi Servo Control Setup

This guide walks you through setting up pigpio for servo control on a Raspberry Pi.

## Installation

### Option 1: Install Python Bindings from Debian (Recommended)

```bash
sudo apt update
sudo apt install python3-pigpio pigpio-tools
```

### Option 2: Build and Install pigpiod from Source

```bash
cd ~
sudo apt install git build-essential
git clone https://github.com/joan2937/pigpio.git
cd pigpio
make
sudo make install
```

## Starting the Daemon

The pigpio daemon must be running before you can control the servos. Start it with:

```bash
sudo pigpiod
```

**Note:** You'll need to run this command each time you reboot the Raspberry Pi.

### Verify the Daemon is Running

Check if the daemon is alive:

```bash
pigs t
```

If it prints a timestamp number, the daemon is working correctly.

## Usage

### Running the Keyboard Control Script

Use keyboard controls to operate the servos:

```bash
python keyboard_servo.py
```

**Keyboard Controls:**
- `a` / `d` - Blue servo decrease/increase
- `w` / `s` - Green servo increase/decrease
- `g` - Toggle game mode
- `q` - Quit

## Debugging

If you need to test the servos directly, you can send commands manually:

```bash
sudo pigpiod
pigs s 12 1500  # Send pulse width 1500 to GPIO pin 12
pigs s 13 1500  # Send pulse width 1500 to GPIO pin 13
```

These commands set both servos to their neutral position (1500 microseconds pulse width).

## ESP32 Alternative (sketch_nov6a.ino)

An alternative implementation using an **ESP32 microcontroller** with physical button controls is available in `sketch_nov6a.ino`.
