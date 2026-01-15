# 1. change to laptop output ip address
# 2. chX mod and run this file on Pi
# 3. in windows, cd to output folder, then run


# $log = "pi_runtime.log"
# $listener = [System.Net.Sockets.TcpListener]::new([Net.IPAddress]::Any, 9999)
# $listener.Start()

# while ($true) {
#     $client = $listener.AcceptTcpClient()
#     $reader = New-Object System.IO.StreamReader($client.GetStream())

#     while (($line = $reader.ReadLine()) -ne $null) {
#         $line | Tee-Object -FilePath $log -Append
#     }

#     $client.Close()
# }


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
