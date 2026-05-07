#!/bin/bash

echo "=== Asterisk Diagnostic Script ==="
echo ""

echo "1. Checking Asterisk service status:"
sudo systemctl status asterisk --no-pager
echo ""

echo "2. Recent Asterisk logs (last 20 lines):"
sudo journalctl -u asterisk -n 20 --no-pager
echo ""

echo "3. Checking for configuration syntax errors:"
sudo asterisk -C /etc/asterisk/asterisk.conf -rx "core show config mappings" 2>&1 | head -20
echo ""

echo "4. Checking file permissions:"
ls -la /etc/asterisk/*.conf | head -10
echo ""

echo "5. Checking if Asterisk user exists:"
id asterisk
echo ""

echo "6. Trying to start Asterisk in foreground (verbose mode) for 5 seconds:"
echo "This will show detailed startup errors..."
timeout 5 sudo asterisk -C /etc/asterisk/asterisk.conf -cvvvv 2>&1 | head -50
echo ""

echo "7. Checking for port conflicts (5060):"
sudo netstat -tulpn | grep :5060 || sudo ss -tulpn | grep :5060
echo ""

echo "=== End of diagnostics ==="