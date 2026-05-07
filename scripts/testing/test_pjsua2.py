"""Test script for PJSUA2 SIP connection."""

import sys
import time
import pjsua2 as pj
from loguru import logger


class TestAccount(pj.Account):
    """Test account for receiving calls."""
    
    def onRegState(self, prm):
        """Handle registration state changes."""
        info = self.getInfo()
        logger.info(f"Registration status: {info.regStatusText} ({info.regStatus})")
    
    def onIncomingCall(self, prm):
        """Handle incoming calls."""
        call = pj.Call(self, prm.callId)
        call_info = call.getInfo()
        logger.info(f"Incoming call from {call_info.remoteUri}")
        
        # Auto-answer for testing
        call_op_param = pj.CallOpParam()
        call_op_param.statusCode = 200
        call.answer(call_op_param)


def test_pjsua2_connection(sip_user, sip_pass, sip_domain, sip_proxy=None):
    """Test PJSUA2 connection to SIP server."""
    ep = None
    
    try:
        # Create endpoint
        logger.info("Creating PJSUA2 endpoint...")
        ep = pj.Endpoint()
        ep.libCreate()
        
        # Configure endpoint
        ep_cfg = pj.EpConfig()
        ep_cfg.logConfig.level = 4
        ep_cfg.logConfig.consoleLevel = 4
        
        # Initialize
        ep.libInit(ep_cfg)
        
        # Create UDP transport
        logger.info("Creating transport...")
        transport_cfg = pj.TransportConfig()
        transport_cfg.port = 5060
        
        transport = ep.transportCreate(pj.PJSIP_TRANSPORT_UDP, transport_cfg)
        logger.info(f"Transport created on port {transport_cfg.port}")
        
        # Start endpoint
        ep.libStart()
        logger.info("Endpoint started")
        
        # Configure account
        acc_cfg = pj.AccountConfig()
        acc_cfg.idUri = f"sip:{sip_user}@{sip_domain}"
        
        if sip_proxy:
            acc_cfg.regConfig.registrarUri = f"sip:{sip_proxy}"
        else:
            acc_cfg.regConfig.registrarUri = f"sip:{sip_domain}"
        
        # Set credentials
        cred = pj.AuthCredInfo()
        cred.scheme = "digest"
        cred.realm = "*"
        cred.username = sip_user
        cred.dataType = pj.PJSIP_CRED_DATA_PLAIN_PASSWD
        cred.data = sip_pass
        
        acc_cfg.sipConfig.authCreds.append(cred)
        
        # Create account
        logger.info("Creating account...")
        acc = TestAccount()
        acc.create(acc_cfg)
        
        # Wait for registration
        logger.info("Waiting for registration...")
        timeout = 10
        start = time.time()
        
        while time.time() - start < timeout:
            info = acc.getInfo()
            if info.regStatus == pj.PJSIP_SC_OK:
                logger.success("Registration successful!")
                break
            time.sleep(0.5)
        else:
            logger.error("Registration timeout!")
            return False
        
        # Test making a call (optional)
        logger.info("\nAccount is registered and ready to make/receive calls.")
        logger.info("Press Ctrl+C to exit...")
        
        # Keep running
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("\nShutting down...")
    except Exception as e:
        logger.error(f"Error: {e}")
        return False
    finally:
        if ep:
            ep.libDestroy()
            logger.info("Endpoint destroyed")
    
    return True


def main():
    """Main test function."""
    logger.info("PJSUA2 Connection Test")
    logger.info("=" * 50)
    
    # Check if PJSUA2 is installed
    try:
        import pjsua2
        logger.success("PJSUA2 module found")
    except ImportError:
        logger.error("PJSUA2 module not found! Please run: ./scripts/install_pjsua2.sh")
        return 1
    
    # Get credentials
    if len(sys.argv) < 4:
        print("\nUsage: python test_pjsua2.py <sip_user> <sip_pass> <sip_domain> [sip_proxy]")
        print("\nExample:")
        print("  python test_pjsua2.py alice mysecret sip.example.com")
        print("  python test_pjsua2.py alice mysecret example.com proxy.example.com:5060")
        return 1
    
    sip_user = sys.argv[1]
    sip_pass = sys.argv[2]
    sip_domain = sys.argv[3]
    sip_proxy = sys.argv[4] if len(sys.argv) > 4 else None
    
    # Test connection
    success = test_pjsua2_connection(sip_user, sip_pass, sip_domain, sip_proxy)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main()) 