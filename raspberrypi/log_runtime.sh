#!/bin/bash
LAPTOP_IP=192.168.2.132
PORT=9999

while true; do
  {
    echo "START $(date -Is)"
    while true; do
      echo "ALIVE $(date -Is)"
      sleep 30
    done
  } | nc $LAPTOP_IP $PORT

  # if connection drops, wait a bit and reconnect
  sleep 2
done
