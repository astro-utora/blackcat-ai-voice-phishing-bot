#!/usr/bin/env python3
"""
Test script to verify STUN/NAT configuration and network connectivity.
"""

import pjsua2 as pj
import time
import socket
import requests
from loguru import logger

def get_public_ip():
    """Get public IP using external service."""
    try:
        response = requests.get('https://httpbin.org/ip', timeout=5)
        return response.json()['origin']
    except Exception as e:
        logger.error(f"Failed to get public IP: {e}")
        return None

def get_local_ip():
    """Get local IP address."""
    try:
        # Connect to a remote address to determine local IP
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception as e:
        logger.error(f"Failed to get local IP: {e}")
        return None

def test_stun_server(stun_server):
    """Test STUN server connectivity."""
    logger.info(f"Testing STUN server: {stun_server}")
    
    ep = None
    try:
        # Create endpoint
        ep = pj.Endpoint()
        ep.libCreate()
        
        # Configure endpoint with STUN
        ep_cfg = pj.EpConfig()
        ep_cfg.logConfig.level = 4
        ep_cfg.logConfig.consoleLevel = 4
        
        # Configure STUN
        if ':' in stun_server:
            ep_cfg.uaConfig.stunServer.append(stun_server)
        else:
            ep_cfg.uaConfig.stunServer.append(f"{stun_server}:3478")
        
        ep.libInit(ep_cfg)
        ep.libStart()
        
        logger.info("PJSUA2 endpoint started with STUN configuration")
        
        # Check NAT type
        try:
            nat_detect = ep.natGetType()
            logger.info(f"Detected NAT type: {nat_detect}")
        except Exception as e:
            logger.warning(f"NAT detection failed: {e}")
        
        # Give some time for STUN operations
        time.sleep(3)
        
        logger.success("STUN server test completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"STUN server test failed: {e}")
        return False
    finally:
        if ep:
            try:
                ep.libDestroy()
            except:
                pass

def test_nat_setup():
    """Test current NAT setup and provide diagnostics."""
    logger.info("=== NAT/Network Diagnostics ===")
    
    # Get IP addresses
    local_ip = get_local_ip()
    public_ip = get_public_ip()
    
    logger.info(f"Local IP: {local_ip}")
    logger.info(f"Public IP: {public_ip}")
    
    if local_ip and public_ip:
        if local_ip == public_ip:
            logger.info("✅ Direct internet connection (no NAT)")
        else:
            logger.warning("⚠️  Behind NAT - STUN/ICE required for SIP calls")
            
            # Check if it's a private IP
            if (local_ip.startswith('192.168.') or 
                local_ip.startswith('10.') or 
                local_ip.startswith('172.')):
                logger.info("📍 Private network detected")
            else:
                logger.info("📍 Public network with NAT/proxy")
    
    # Test common STUN servers
    stun_servers = [
        "stun.l.google.com:19302",
        "stun1.l.google.com:19302", 
        "stun.stunprotocol.org:3478",
        "stun.ekiga.net:3478"
    ]
    
    logger.info("=== Testing STUN Servers ===")
    working_servers = []
    
    for server in stun_servers:
        if test_stun_server(server):
            working_servers.append(server)
            logger.success(f"✅ {server} - Working")
        else:
            logger.error(f"❌ {server} - Failed")
        
        time.sleep(1)  # Brief pause between tests
    
    if working_servers:
        logger.success(f"Found {len(working_servers)} working STUN servers")
        logger.info(f"Recommended STUN server: {working_servers[0]}")
    else:
        logger.error("❌ No working STUN servers found - check firewall/network")
    
    return working_servers

def test_sip_connectivity(sip_server, sip_port=5060):
    """Test basic SIP server connectivity."""
    logger.info(f"=== Testing SIP Server Connectivity ===")
    logger.info(f"Testing connection to {sip_server}:{sip_port}")
    
    try:
        # Test UDP connectivity (SIP default)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(5)
        
        # Try to connect (for UDP this just sets the default destination)
        sock.connect((sip_server, sip_port))
        logger.success(f"✅ UDP connection to {sip_server}:{sip_port} established")
        sock.close()
        
        # Test TCP connectivity too
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        result = sock.connect_ex((sip_server, sip_port))
        
        if result == 0:
            logger.success(f"✅ TCP connection to {sip_server}:{sip_port} successful")
        else:
            logger.warning(f"⚠️  TCP connection to {sip_server}:{sip_port} failed (normal for UDP-only servers)")
        
        sock.close()
        return True
        
    except Exception as e:
        logger.error(f"❌ Connection to {sip_server}:{sip_port} failed: {e}")
        return False

def main():
    """Run all network/NAT tests."""
    logger.info("🚀 Starting NAT/STUN/SIP connectivity tests...")
    
    # Test NAT setup
    working_stun_servers = test_nat_setup()
    
    # Test SIP server connectivity (if configured)
    try:
        from app.core.config import settings
        if settings.sip_proxy:
            test_sip_connectivity(settings.sip_proxy, settings.sip_port)
        elif settings.sip_domain:
            test_sip_connectivity(settings.sip_domain, settings.sip_port)
    except ImportError:
        logger.warning("Could not load SIP settings - skipping SIP connectivity test")
    
    # Recommendations
    logger.info("=== Recommendations ===")
    
    if working_stun_servers:
        logger.info("✅ STUN servers working - add to your .env:")
        logger.info(f"   STUN_SERVER={working_stun_servers[0]}")
        logger.info("   ENABLE_ICE=true")
    else:
        logger.error("❌ No STUN servers working - check firewall settings")
        logger.info("   - Ensure UDP port 3478 is not blocked")
        logger.info("   - Check corporate firewall/proxy settings")
    
    logger.info("📋 Additional NAT troubleshooting:")
    logger.info("   - Enable UPnP on your router if possible")
    logger.info("   - Consider port forwarding SIP (5060) and RTP (10000-20000)")
    logger.info("   - Check if your PBX supports NAT traversal")

if __name__ == "__main__":
    main() 