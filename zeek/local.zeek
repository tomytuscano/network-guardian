##! Local Zeek configuration for Network Traffic Detection
##! This file is loaded by zeek and includes site-specific customizations

# Load standard scripts
@load base/frameworks/logging
@load base/protocols/conn
@load base/protocols/dns
@load base/protocols/http
@load base/protocols/ssl

# Load policy scripts for better detection
@load policy/protocols/conn/vlan-logging
@load policy/protocols/conn/mac-logging
@load policy/protocols/ssl/validate-certs
@load policy/frameworks/notice/extend-email/hostnames

# Load the Kafka plugin configuration
@load ./kafka-plugin.zeek

# Tune connection analysis for better flow detection
redef tcp_content_delivery_ports_orig = { };
redef tcp_content_delivery_ports_resp = { };

# Enable more detailed connection tracking
redef Conn::default_ports = {
    80/tcp, 443/tcp, 8080/tcp, 8443/tcp,  # HTTP/HTTPS
    22/tcp, 23/tcp, 21/tcp,                # SSH/Telnet/FTP
    25/tcp, 465/tcp, 587/tcp,              # SMTP
    110/tcp, 995/tcp,                      # POP3
    143/tcp, 993/tcp,                      # IMAP
    53/tcp, 53/udp,                        # DNS
    123/udp,                               # NTP
    1194/udp, 1194/tcp,                    # OpenVPN
    500/udp, 4500/udp,                     # IKE/IPSec
    1723/tcp,                              # PPTP
    6881/tcp, 6881/udp,                    # BitTorrent
    51413/tcp, 51413/udp,                  # BitTorrent
};

# Log configuration - ensure conn.log has all fields we need
redef Conn::default_ports += {
    # VPN-related ports
    443/tcp,      # SSL VPN
    1194/udp,     # OpenVPN
    1194/tcp,     # OpenVPN (TCP)
    500/udp,      # IKE
    4500/udp,     # NAT-T
    1701/udp,     # L2TP
    1723/tcp,     # PPTP
};

# Capture more bytes for better entropy analysis (if payload analysis enabled)
# redef dpd_buffer_size = 8192;

# Node name for multi-node deployments
redef Cluster::node = getenv("ZEEK_NODE_NAME") == "" ? "standalone" : getenv("ZEEK_NODE_NAME");
