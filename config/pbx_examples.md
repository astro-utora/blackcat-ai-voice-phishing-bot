# PBX Configuration Examples

This document provides configuration examples for connecting the AI Voice Agent to various PBX systems.

## Asterisk

### Basic SIP Configuration

```ini
# In sip.conf
[aivoiceagent]
type=friend
context=default
host=dynamic
secret=strongpassword123
nat=yes
qualify=yes
canreinvite=no
disallow=all
allow=ulaw
allow=alaw
allow=opus
```

### .env Configuration

```bash
SIP_USERNAME=aivoiceagent
SIP_PASSWORD=strongpassword123
SIP_DOMAIN=your-asterisk-server.com
SIP_PROXY=your-asterisk-server.com
SIP_PORT=5060
```

## FreeSWITCH

### User Directory Configuration

```xml
<!-- In directory/default/aivoiceagent.xml -->
<user id="aivoiceagent">
  <params>
    <param name="password" value="strongpassword123"/>
    <param name="vm-password" value="1234"/>
  </params>
  <variables>
    <variable name="toll_allow" value="domestic,international,local"/>
    <variable name="accountcode" value="aivoiceagent"/>
    <variable name="user_context" value="default"/>
    <variable name="effective_caller_id_name" value="AI Voice Agent"/>
    <variable name="effective_caller_id_number" value="1000"/>
  </variables>
</user>
```

### .env Configuration

```bash
SIP_USERNAME=aivoiceagent@your-domain.com
SIP_PASSWORD=strongpassword123
SIP_DOMAIN=your-domain.com
SIP_PROXY=your-freeswitch-server.com:5080
SIP_PORT=5080
```

## 3CX

### Extension Configuration

1. Log into 3CX Management Console
2. Go to Extensions
3. Add new extension:
   - Extension Number: 1001
   - First Name: AI
   - Last Name: VoiceAgent
   - Authentication ID: aivoiceagent
   - Authentication Password: [generate strong password]

### .env Configuration

```bash
SIP_USERNAME=aivoiceagent
SIP_PASSWORD=your-generated-password
SIP_DOMAIN=your-3cx-domain.3cx.com
SIP_PROXY=your-3cx-domain.3cx.com:5060
SIP_PORT=5060
```

## VoIP Providers

### Twilio SIP Trunk

```bash
SIP_USERNAME=your-twilio-sip-username
SIP_PASSWORD=your-twilio-sip-password
SIP_DOMAIN=yourdomain.sip.twilio.com
SIP_PROXY=yourdomain.pstn.twilio.com
SIP_PORT=5060
```

### Nexmo/Vonage

```bash
SIP_USERNAME=your-nexmo-username
SIP_PASSWORD=your-nexmo-password
SIP_DOMAIN=sip.nexmo.com
SIP_PROXY=sip.nexmo.com
SIP_PORT=5060
```

### Generic SIP Provider

```bash
SIP_USERNAME=your-account-id
SIP_PASSWORD=your-sip-password
SIP_DOMAIN=sip.provider.com
SIP_PROXY=proxy.provider.com
SIP_PORT=5060
```

## Troubleshooting Tips

### NAT Issues

If behind NAT, ensure these settings:
- Enable STUN: Add to your .env
  ```bash
  STUN_SERVER=stun.l.google.com:19302
  ```
- Configure port forwarding for RTP ports (10000-20000)

### Codec Support

The AI Voice Agent supports:
- G.711 (PCMU/PCMA) - Best compatibility
- Opus - Best quality
- Speex - Good compression

Ensure your PBX has at least one of these codecs enabled.

### Firewall Configuration

Open these ports:
- SIP: 5060 (UDP/TCP)
- RTP: 10000-20000 (UDP)

### Registration Issues

1. Check credentials are correct
2. Verify domain/proxy settings
3. Test with: `python scripts/test_pjsua2.py`
4. Check PBX logs for authentication errors

### Audio Quality

For best audio quality:
1. Use Opus codec if supported
2. Ensure sufficient bandwidth (at least 100kbps)
3. Minimize network latency (<50ms to PBX)

## Security Recommendations

1. **Use Strong Passwords**: Generate random passwords of at least 16 characters
2. **IP Whitelisting**: Restrict SIP access to known IPs
3. **Encryption**: Enable SRTP if your PBX supports it
4. **Separate Network**: Run the AI agent on a separate VLAN
5. **Monitor Usage**: Set up alerts for unusual call patterns 