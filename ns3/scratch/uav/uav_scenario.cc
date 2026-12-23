#include "ns3/aodv-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/olsr-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/sgmarl-common.h"
#include "ns3/rlsr-helper.h"
#include "ns3/rlsr-routing.h"
#include "ns3/sgmarl-helper.h"
#include "ns3/qlearning-helper.h"
#include "ns3/qlearning-routing.h"
#include "ns3/sgmarl-routing.h"
#include <cstdio>
#include "ns3/traffic-control-module.h"
#include "ns3/wifi-module.h"
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;
namespace fs = std::filesystem;
NS_LOG_COMPONENT_DEFINE("SgMarlUavScenario");

struct ControlStats { uint64_t controlPackets = 0; uint64_t controlBytes = 0;
    std::map<uint16_t, std::pair<uint64_t, uint64_t>> ctrlByPort; double warmupSec = 30.0; };
static ControlStats g_ctrlStats;
static std::ofstream g_traceFile;

struct RecoveryStats
{
    std::map<std::pair<Ipv4Address, uint16_t>, double> activeBreakSec;
    std::vector<double> recoveryMs;
    uint64_t breakEvents = 0;
    double warmupSec = 30.0;
};
static RecoveryStats g_recoveryStats;

struct LayerDropStats {
    uint64_t ipDrop = 0, arpDrop = 0, qdiscDrop = 0, phyRxDrop = 0;
};
static LayerDropStats g_layerDrops;
static void OnIpDrop(const Ipv4Header&, Ptr<const Packet>, Ipv4L3Protocol::DropReason, Ptr<Ipv4>, uint32_t) { g_layerDrops.ipDrop++; }
static std::map<std::string, uint64_t> g_arpDropByCtx;
static std::map<std::string, uint64_t> g_qdiscDropByCtx;
static void OnArpDropCtx(std::string ctx, Ptr<const Packet>) { g_layerDrops.arpDrop++; g_arpDropByCtx[ctx]++; }
static void OnQdiscDropCtx(std::string ctx, Ptr<const QueueDiscItem>) { g_layerDrops.qdiscDrop++; g_qdiscDropByCtx[ctx]++; }
static void OnPhyRxDrop(Ptr<const Packet>, WifiPhyRxfailureReason) { g_layerDrops.phyRxDrop++; }


static void
OnLinkBreakDetected(Ipv4Address srcIp, uint16_t dstPort)
{
    double now = Simulator::Now().GetSeconds();
    if (now < g_recoveryStats.warmupSec) return;
    g_recoveryStats.breakEvents++;
    auto key = std::make_pair(srcIp, dstPort);
    if (g_recoveryStats.activeBreakSec.find(key) == g_recoveryStats.activeBreakSec.end())
    {
        g_recoveryStats.activeBreakSec[key] = now;
    }
}

static void
OnSinkRxWithAddresses(Ptr<const Packet>, const Address& from, const Address& localAddr)
{
    if (!InetSocketAddress::IsMatchingType(from) || !InetSocketAddress::IsMatchingType(localAddr)) return;
    auto key = std::make_pair(InetSocketAddress::ConvertFrom(from).GetIpv4(),
                              InetSocketAddress::ConvertFrom(localAddr).GetPort());
    auto it = g_recoveryStats.activeBreakSec.find(key);
    if (it != g_recoveryStats.activeBreakSec.end())
    {
        double recMs = (Simulator::Now().GetSeconds() - it->second) * 1000.0;
        if (recMs >= 0.0) g_recoveryStats.recoveryMs.push_back(recMs);
        g_recoveryStats.activeBreakSec.erase(it);
    }
}

static void
ForceUavLinkBreak(Ptr<Node> uavNode, uint32_t uavIdx)
{
    for (uint32_t d = 0; d < uavNode->GetNDevices(); ++d)
    {
        if (auto wifi = DynamicCast<WifiNetDevice>(uavNode->GetDevice(d)))
        {
            if (auto phy = wifi->GetPhy())
            {
                phy->SetSleepMode();
                std::cout << "[FORCED BREAK] t=" << Simulator::Now().GetSeconds()
                          << "s: UAV " << uavIdx << " Wi-Fi PHY set to sleep" << std::endl;
            }
        }
    }
}


static void TraceControlTx(Ptr<const Packet> packet, double) {
    if (Simulator::Now().GetSeconds() < g_ctrlStats.warmupSec) return;
    Ptr<Packet> copy = packet->Copy();
    WifiMacHeader macHdr;
    if (copy->PeekHeader(macHdr)) copy->RemoveHeader(macHdr);
    LlcSnapHeader llc;
    if (!copy->PeekHeader(llc) || llc.GetType() != 0x0800) return;
    copy->RemoveHeader(llc);
    Ipv4Header ipHdr;
    if (!copy->PeekHeader(ipHdr) || ipHdr.GetProtocol() != 17) return;
    copy->RemoveHeader(ipHdr);
    UdpHeader udpHdr;
    if (!copy->PeekHeader(udpHdr)) return;
    uint16_t d = udpHdr.GetDestinationPort(), s = udpHdr.GetSourcePort();
    if (d == 698 || s == 698 || d == 654 || s == 654 || (d >= 50000 && d <= 50010)) {
        g_ctrlStats.controlPackets++;
        g_ctrlStats.controlBytes += packet->GetSize();
        g_ctrlStats.ctrlByPort[d].first++;
        g_ctrlStats.ctrlByPort[d].second += packet->GetSize();
    }
}

static void LogMobilityTrace(NodeContainer uavs, double intervalSec, double endSec) {
    double now = Simulator::Now().GetSeconds();
    for (uint32_t i = 0; i < uavs.GetN(); ++i) {
        Ptr<MobilityModel> mob = uavs.Get(i)->GetObject<MobilityModel>();
        Vector p = mob->GetPosition(), v = mob->GetVelocity();
        g_traceFile << std::fixed << std::setprecision(3) << now << "," << i << ","
                    << p.x << "," << p.y << "," << p.z << "," << v.x << "," << v.y << "," << v.z << "\n";
    }
    if (now + intervalSec <= endSec + 1e-6)
        Simulator::Schedule(Seconds(intervalSec), &LogMobilityTrace, uavs, intervalSec, endSec);
}
static YansWifiPhyHelper CreateConfiguredWifiPhy(const YAML::Node& cfg) {
    auto lossCfg = cfg["wireless"]["propagation_loss"];
    double txPower = cfg["wireless"]["tx_power_dbm"].as<double>(18.0);
    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel",
                               "Exponent", DoubleValue(lossCfg["log_distance_exponent"].as<double>(2.2)),
                               "ReferenceDistance", DoubleValue(lossCfg["reference_distance_m"].as<double>(1.0)),
                               "ReferenceLoss", DoubleValue(lossCfg["reference_loss_db"].as<double>(46.6777)));
    channel.AddPropagationLoss("ns3::NakagamiPropagationLossModel",
                               "m0", DoubleValue(lossCfg["nakagami_m0"].as<double>(1.5)),
                               "m1", DoubleValue(lossCfg["nakagami_m1"].as<double>(1.0)),
                               "m2", DoubleValue(lossCfg["nakagami_m2"].as<double>(0.75)));
    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    phy.Set("TxPowerStart", DoubleValue(txPower));
    phy.Set("TxPowerEnd", DoubleValue(txPower));
    return phy;
}

static int RunChannelCalibration(const YAML::Node& cfg, const std::string& traceDir, uint32_t seed) {
    fs::create_directories(traceDir);
    std::string outPath = traceDir + "/channel_table.csv";
    std::ofstream out(outPath);
    out << "distance_m,tx_packets,rx_packets,success_rate\n";
    const uint32_t numPackets = 200, pktSize = 512;
    for (uint32_t dist = 10; dist <= 450; dist += 10) {
        RngSeedManager::SetSeed(seed);
        RngSeedManager::SetRun(dist);
        NodeContainer nodes; nodes.Create(2);
        WifiHelper wifi;
        wifi.SetStandard(WIFI_STANDARD_80211n);
        wifi.SetRemoteStationManager("ns3::MinstrelHtWifiManager");
        YansWifiPhyHelper phy = CreateConfiguredWifiPhy(cfg);
        WifiMacHelper mac; mac.SetType("ns3::AdhocWifiMac");
        NetDeviceContainer devices = wifi.Install(phy, mac, nodes);
        MobilityHelper mob;
        Ptr<ListPositionAllocator> posAlloc = CreateObject<ListPositionAllocator>();
        posAlloc->Add(Vector(0.0, 0.0, 100.0));
        posAlloc->Add(Vector(static_cast<double>(dist), 0.0, 100.0));
        mob.SetPositionAllocator(posAlloc);
        mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        mob.Install(nodes);
        InternetStackHelper stack; stack.Install(nodes);
        Ipv4AddressHelper ipv4; ipv4.SetBase("10.99.0.0", "255.255.255.0");
        Ipv4InterfaceContainer ifaces = ipv4.Assign(devices);
        PacketSinkHelper sinkHelper("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 9000));
        auto sinkApp = sinkHelper.Install(nodes.Get(1));
        sinkApp.Start(Seconds(0.5)); sinkApp.Stop(Seconds(12.0));
        UdpClientHelper client(ifaces.GetAddress(1), 9000);
        client.SetAttribute("MaxPackets", UintegerValue(numPackets));
        client.SetAttribute("Interval", TimeValue(MilliSeconds(30)));
        client.SetAttribute("PacketSize", UintegerValue(pktSize));
        auto clientApp = client.Install(nodes.Get(0));
        clientApp.Start(Seconds(1.0)); clientApp.Stop(Seconds(11.0));
        Simulator::Stop(Seconds(12.5)); Simulator::Run();
        Ptr<PacketSink> sink = DynamicCast<PacketSink>(sinkApp.Get(0));
        uint64_t rxPackets = sink->GetTotalRx() / pktSize;
        double rate = static_cast<double>(rxPackets) / static_cast<double>(numPackets);
        out << dist << "," << numPackets << "," << rxPackets << "," << std::fixed << std::setprecision(4) << rate << "\n";
        Simulator::Destroy();
    }
    out.close();
    std::cout << "[CALIBRATION] Wrote channel table to " << outPath << std::endl;
    return 0;
}
struct FlowMeta {
    std::string cls;
    double deadlineMs;
    uint8_t tos;
};
static std::map<uint16_t, FlowMeta> g_flowMeta;

static void InstallTraffic(const YAML::Node& cfg, const std::string& scenario, NodeContainer& uavs,
                           NodeContainer& routers, const Ipv4InterfaceContainer& wiredRouterIfaces,
                           double warmupSec, double durationSec, bool enableQos) {
    g_flowMeta.clear();
    uint16_t basePort = 10000;
    Ptr<Node> sinkNode = routers.Get(0);
    Ipv4Address sinkAddr = wiredRouterIfaces.GetAddress(0);
    uint32_t nUavs = uavs.GetN();
    auto addSink = [&](uint16_t port) {
        PacketSinkHelper sink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
        auto sApp = sink.Install(sinkNode); sApp.Start(Seconds(1.0)); sApp.Stop(Seconds(durationSec));
    };
    if (scenario == "A") {
        auto scA = cfg["traffic"]["A"];
        for (uint32_t f = 0; f < scA["emergency_alert"]["flows"].as<uint32_t>(2); ++f) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            UdpClientHelper c(dst);
            c.SetAttribute("MaxPackets", UintegerValue(1000000));
            c.SetAttribute("Interval", TimeValue(Seconds(scA["emergency_alert"]["interval_s"].as<double>(2.0))));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scA["emergency_alert"]["tos"].as<uint32_t>(0xB8)) : 0x00;
            c.SetAttribute("PacketSize", UintegerValue(scA["emergency_alert"]["packet_size_bytes"].as<uint32_t>(256)));
            c.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"emergency_alert", scA["emergency_alert"]["deadline_ms"].as<double>(100.0), tos};
            auto app = c.Install(uavs.Get(f % nUavs)); app.Start(Seconds(warmupSec + 0.1 * f)); app.Stop(Seconds(durationSec - 1.0));
        }
        for (uint32_t f = 0; f < scA["voice"]["flows"].as<uint32_t>(2); ++f) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            UdpClientHelper c(dst);
            c.SetAttribute("MaxPackets", UintegerValue(1000000));
            c.SetAttribute("Interval", TimeValue(Seconds(scA["voice"]["interval_s"].as<double>(0.02))));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scA["voice"]["tos"].as<uint32_t>(0x88)) : 0x00;
            c.SetAttribute("PacketSize", UintegerValue(scA["voice"]["packet_size_bytes"].as<uint32_t>(160)));
            c.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"voice", scA["voice"]["deadline_ms"].as<double>(150.0), tos};
            auto app = c.Install(uavs.Get((2 + f) % nUavs)); app.Start(Seconds(warmupSec + 0.2 * f)); app.Stop(Seconds(durationSec - 1.0));
        }
        for (uint32_t f = 0; f < scA["video"]["flows"].as<uint32_t>(1); ++f) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            OnOffHelper o("ns3::UdpSocketFactory", dst);
            o.SetAttribute("DataRate", StringValue("1Mbps"));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scA["video"]["tos"].as<uint32_t>(0x68)) : 0x00;
            o.SetAttribute("PacketSize", UintegerValue(scA["video"]["packet_size_bytes"].as<uint32_t>(1200)));
            o.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"video", scA["video"]["deadline_ms"].as<double>(250.0), tos};
            o.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
            o.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
            auto app = o.Install(uavs.Get((4 + f) % nUavs)); app.Start(Seconds(warmupSec + 0.5)); app.Stop(Seconds(durationSec - 1.0));
        }
        for (uint32_t f = 0; f < scA["background_bulk"]["flows"].as<uint32_t>(1); ++f) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            OnOffHelper o("ns3::UdpSocketFactory", dst);
            o.SetAttribute("DataRate", StringValue("2Mbps"));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scA["background_bulk"]["tos"].as<uint32_t>(0x00)) : 0x00;
            o.SetAttribute("PacketSize", UintegerValue(scA["background_bulk"]["packet_size_bytes"].as<uint32_t>(1400)));
            o.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"background_bulk", scA["background_bulk"]["deadline_ms"].as<double>(2000.0), tos};
            o.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
            o.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
            auto app = o.Install(uavs.Get((5 + f) % nUavs)); app.Start(Seconds(warmupSec + 1.0)); app.Stop(Seconds(durationSec - 1.0));
        }
    } else {
        auto scB = cfg["traffic"]["B"];
        for (uint32_t u = 0; u < nUavs; ++u) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            UdpClientHelper c(dst);
            c.SetAttribute("MaxPackets", UintegerValue(1000000));
            c.SetAttribute("Interval", TimeValue(Seconds(scB["soil_temp_sensor"]["interval_s"].as<double>(10.0))));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scB["soil_temp_sensor"]["tos"].as<uint32_t>(0x28)) : 0x00;
            c.SetAttribute("PacketSize", UintegerValue(scB["soil_temp_sensor"]["packet_size_bytes"].as<uint32_t>(64)));
            c.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"soil_temp_sensor", scB["soil_temp_sensor"]["deadline_ms"].as<double>(1000.0), tos};
            auto app = c.Install(uavs.Get(u)); app.Start(Seconds(warmupSec + 0.1 * u)); app.Stop(Seconds(durationSec - 1.0));
        }
        for (uint32_t f = 0; f < scB["crop_image"]["flows"].as<uint32_t>(2); ++f) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            OnOffHelper o("ns3::UdpSocketFactory", dst);
            o.SetAttribute("DataRate", StringValue("800kbps"));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scB["crop_image"]["tos"].as<uint32_t>(0x00)) : 0x00;
            o.SetAttribute("PacketSize", UintegerValue(scB["crop_image"]["packet_size_bytes"].as<uint32_t>(1400)));
            o.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"crop_image", scB["crop_image"]["deadline_ms"].as<double>(5000.0), tos};
            o.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=5]"));
            o.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=55]"));
            auto app = o.Install(uavs.Get((f * 3) % nUavs)); app.Start(Seconds(warmupSec + 2.0 + f)); app.Stop(Seconds(durationSec - 1.0));
        }
        for (uint32_t f = 0; f < scB["disease_alert"]["flows"].as<uint32_t>(2); ++f) {
            uint16_t port = basePort++; addSink(port);
            InetSocketAddress dst(sinkAddr, port); 
            OnOffHelper o("ns3::UdpSocketFactory", dst);
            o.SetAttribute("DataRate", StringValue("100kbps"));
            uint8_t tos = enableQos ? static_cast<uint8_t>(scB["disease_alert"]["tos"].as<uint32_t>(0xB8)) : 0x00;
            o.SetAttribute("PacketSize", UintegerValue(scB["disease_alert"]["packet_size_bytes"].as<uint32_t>(256)));
            o.SetAttribute("Tos", UintegerValue(tos));
            g_flowMeta[port] = {"disease_alert", scB["disease_alert"]["deadline_ms"].as<double>(200.0), tos};
            o.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=0.021]"));
            o.SetAttribute("OffTime", StringValue("ns3::ExponentialRandomVariable[Mean=5.0]"));
            auto app = o.Install(uavs.Get((1 + f * 4) % nUavs)); app.Start(Seconds(warmupSec + 0.5 + f)); app.Stop(Seconds(durationSec - 1.0));
        }
    }
}

static void UpdateRlsrController(NodeContainer wirelessNodes, uint32_t nUavs,
                                 Ipv4InterfaceContainer wirelessIfaces, Ipv4Address sinkAddr,
                                 double radioRange, std::string bridgeScript, double endSec) {
    double now = Simulator::Now().GetSeconds();
    if (now >= g_ctrlStats.warmupSec) {
        g_ctrlStats.controlPackets += nUavs;
        g_ctrlStats.controlBytes += nUavs * 64;
    }

    std::string inPath = "/tmp/rlsr_in.json";
    std::ofstream jf(inPath);
    jf << "{\"edges\":[";
    bool first = true;
    uint32_t nAll = wirelessNodes.GetN();
    for (uint32_t i = 0; i < nAll; ++i) {
        Vector pi = wirelessNodes.Get(i)->GetObject<MobilityModel>()->GetPosition();
        for (uint32_t j = i + 1; j < nAll; ++j) {
            Vector pj = wirelessNodes.Get(j)->GetObject<MobilityModel>()->GetPosition();
            double d = CalculateDistance(pi, pj);
            if (d < radioRange) {
                if (!first) jf << ",";
                first = false;
                jf << "{\"u\":" << i << ",\"v\":" << j << ",\"cost\":" << (1.0 + d / radioRange) << "}";
            }
        }
    }
    jf << "],\"flows\":[";
    for (uint32_t u = 0; u < nUavs; ++u) {
        if (u > 0) jf << ",";
        jf << "{\"src\":" << u << ",\"dst\":" << nUavs << "}";
    }
    jf << "]}";
    jf.close();

    std::string cmd = "python3 " + bridgeScript + " < " + inPath;
    FILE* pipe = popen(cmd.c_str(), "r");
    std::string out;
    if (pipe) {
        char buf[1024];
        while (fgets(buf, sizeof(buf), pipe)) out += buf;
        pclose(pipe);
    }

    // Parse routes of form "u->gw": [u, h1, h2, ..., gw]
    for (uint32_t u = 0; u < nUavs; ++u) {
        auto rlsr = wirelessNodes.Get(u)->GetObject<sgmarl::RlsrRouting>();
        if (!rlsr) continue;
        std::string key = "\"" + std::to_string(u) + "->" + std::to_string(nUavs) + "\": [";
        auto pos = out.find(key);
        if (pos == std::string::npos) {
            rlsr->ClearRoutes();
            continue;
        }
        pos += key.size();
        auto end = out.find("]", pos);
        std::string listStr = out.substr(pos, end - pos);
        std::vector<Ipv4Address> hops;
        std::stringstream ss(listStr);
        std::string tok;
        bool skipSelf = true;
        while (std::getline(ss, tok, ',')) {
            if (tok.find_first_of("0123456789") == std::string::npos) continue;
            uint32_t nid = std::stoul(tok);
            if (skipSelf) { skipSelf = false; continue; }
            hops.push_back(wirelessIfaces.GetAddress(nid));
        }
        if (!hops.empty()) rlsr->SetRoute(sinkAddr, hops);
        else rlsr->ClearRoutes();
    }

    if (now + 1.0 <= endSec) {
        Simulator::Schedule(Seconds(1.0), &UpdateRlsrController, wirelessNodes, nUavs,
                            wirelessIfaces, sinkAddr, radioRange, bridgeScript, endSec);
    }
}

int main(int argc, char* argv[]) {
    std::string configPath = "scenario/scenario.yaml", protocol = "olsr", scenario = "A", modelPath = "", traceDir = "traces", outputCsv = "";
    uint32_t uavsCount = 0, seed = 1;
    double maxSpeed = -1.0;
    bool calibrateChannel = false, exportTrace = true;

    int32_t failUav = -1;
    double failTimeSec = 100.0;

    Config::SetDefault("ns3::ArpCache::DeadTimeout", TimeValue(Seconds(1.0)));
    Config::SetDefault("ns3::ArpCache::AliveTimeout", TimeValue(Seconds(300.0)));
    Config::SetDefault("ns3::ArpCache::PendingQueueSize", UintegerValue(100));
    CommandLine cmd(__FILE__);
    cmd.AddValue("config", "Path to scenario.yaml", configPath);
    cmd.AddValue("protocol", "Routing protocol", protocol);
    cmd.AddValue("uavs", "Number of UAVs", uavsCount);
    cmd.AddValue("speed", "Max UAV speed (m/s)", maxSpeed);
    cmd.AddValue("scenario", "Scenario A or B", scenario);
    cmd.AddValue("seed", "Random seed", seed);
    cmd.AddValue("model_path", "TorchScript model path", modelPath);
    cmd.AddValue("trace_dir", "Trace directory", traceDir);
    cmd.AddValue("output_csv", "Output CSV path", outputCsv);
    cmd.AddValue("calibrate_channel", "Run channel calibration", calibrateChannel);
    cmd.AddValue("fail_uav", "UAV index to force Wi-Fi sleep (-1 = disabled)", failUav);
    cmd.AddValue("fail_time", "Time in seconds to force UAV link break", failTimeSec);
    cmd.AddValue("export_trace", "Export mobility trace", exportTrace);
    cmd.Parse(argc, argv);

    YAML::Node cfg = YAML::LoadFile(configPath);
    if (calibrateChannel) return RunChannelCalibration(cfg, traceDir, seed);
    if (uavsCount == 0) uavsCount = cfg["nodes"]["dev_uavs"].as<uint32_t>(10);
    if (maxSpeed < 0.0) maxSpeed = cfg["mobility"]["default_speed_mps"].as<double>(10.0);

    const double durationSec = cfg["simulation"]["duration_s"].as<double>(300.0);
    const double warmupSec = cfg["simulation"]["warmup_s"].as<double>(30.0);
    const double traceInterval = cfg["simulation"]["trace_interval_s"].as<double>(0.1);
    g_ctrlStats.warmupSec = warmupSec;
    g_recoveryStats.warmupSec = warmupSec;

    const double areaSide = cfg["area"]["base_width_m"].as<double>(1500.0) *
                            std::sqrt(static_cast<double>(uavsCount) / cfg["area"]["base_uav_count"].as<double>(10.0));
    const double minAlt = cfg["area"]["min_altitude_m"].as<double>(50.0);
    const double maxAlt = cfg["area"]["max_altitude_m"].as<double>(150.0);

    RngSeedManager::SetSeed(seed); RngSeedManager::SetRun(seed);
    NodeContainer uavs, gateways, routers, controller;
    uavs.Create(uavsCount); gateways.Create(2); routers.Create(3); controller.Create(1);
    NodeContainer wirelessNodes; wirelessNodes.Add(uavs); wirelessNodes.Add(gateways);

    MobilityHelper uavMob;
    uavMob.SetPositionAllocator("ns3::RandomBoxPositionAllocator",
        "X", StringValue("ns3::UniformRandomVariable[Min=100|Max=" + std::to_string(areaSide - 100.0) + "]"),
        "Y", StringValue("ns3::UniformRandomVariable[Min=100|Max=" + std::to_string(areaSide - 100.0) + "]"),
        "Z", StringValue("ns3::UniformRandomVariable[Min=" + std::to_string(minAlt) + "|Max=" + std::to_string(maxAlt) + "]"));
    std::string velRv = (maxSpeed <= 0.01) ? "ns3::ConstantRandomVariable[Constant=0.0]"
        : ("ns3::UniformRandomVariable[Min=" + std::to_string(0.5 * maxSpeed) + "|Max=" + std::to_string(maxSpeed) + "]");
    uavMob.SetMobilityModel("ns3::GaussMarkovMobilityModel",
        "Bounds", BoxValue(Box(0.0, areaSide, 0.0, areaSide, minAlt, maxAlt)),
        "TimeStep", TimeValue(Seconds(cfg["mobility"]["time_step_s"].as<double>(0.5))),
        "Alpha", DoubleValue(cfg["mobility"]["alpha"].as<double>(0.85)),
        "MeanVelocity", StringValue(velRv),
        "MeanDirection", StringValue("ns3::UniformRandomVariable[Min=0|Max=6.283185307]"),
        "MeanPitch", StringValue("ns3::UniformRandomVariable[Min=-0.05|Max=0.05]"),
        "NormalVelocity", StringValue("ns3::NormalRandomVariable[Mean=0.0|Variance=1.0|Bound=2.0]"),
        "NormalDirection", StringValue("ns3::NormalRandomVariable[Mean=0.0|Variance=0.2|Bound=0.4]"),
        "NormalPitch", StringValue("ns3::NormalRandomVariable[Mean=0.0|Variance=0.02|Bound=0.04]"));
    uavMob.Install(uavs);

    MobilityHelper fixedMob;
    Ptr<ListPositionAllocator> fixedPos = CreateObject<ListPositionAllocator>();
    fixedPos->Add(Vector(50.0, areaSide * 0.5, 15.0)); fixedPos->Add(Vector(areaSide - 50.0, areaSide * 0.5, 15.0));
    fixedPos->Add(Vector(0.0, areaSide * 0.5, 5.0));   fixedPos->Add(Vector(areaSide * 0.5, 0.0, 5.0));
    fixedPos->Add(Vector(areaSide, areaSide * 0.5, 5.0)); fixedPos->Add(Vector(-50.0, areaSide * 0.5, 5.0));
    fixedMob.SetPositionAllocator(fixedPos);
    fixedMob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    NodeContainer fixedNodes; fixedNodes.Add(gateways); fixedNodes.Add(routers); fixedNodes.Add(controller);
    fixedMob.Install(fixedNodes);

    WifiHelper wifi; wifi.SetStandard(WIFI_STANDARD_80211n);
    wifi.SetRemoteStationManager("ns3::MinstrelHtWifiManager");
    YansWifiPhyHelper phy = CreateConfiguredWifiPhy(cfg);
    WifiMacHelper mac; mac.SetType("ns3::AdhocWifiMac");
    NetDeviceContainer wirelessDevices = wifi.Install(phy, mac, wirelessNodes);
    Config::ConnectWithoutContext("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Phy/PhyTxBegin", MakeCallback(&TraceControlTx));

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue(cfg["wired"]["data_rate"].as<std::string>("100Mbps")));
    p2p.SetChannelAttribute("Delay", StringValue(cfg["wired"]["delay"].as<std::string>("2ms")));
    auto dGw0R0 = p2p.Install(gateways.Get(0), routers.Get(0));
    auto dGw1R2 = p2p.Install(gateways.Get(1), routers.Get(2));
    auto dR0R1  = p2p.Install(routers.Get(0), routers.Get(1));
    auto dR1R2  = p2p.Install(routers.Get(1), routers.Get(2));
    auto dR0Ctrl = p2p.Install(routers.Get(0), controller.Get(0));

    InternetStackHelper stack;
    Ipv4ListRoutingHelper listRouting; Ipv4StaticRoutingHelper staticRouting;
    if (protocol == "olsr") { OlsrHelper olsr; listRouting.Add(olsr, 10); listRouting.Add(staticRouting, 0); }
    else if (protocol == "aodv") { AodvHelper aodv; listRouting.Add(aodv, 10); listRouting.Add(staticRouting, 0); }
    else if (protocol == "rlsr") { sgmarl::RlsrHelper rlsr; listRouting.Add(rlsr, 10); listRouting.Add(staticRouting, 0); }
    else if (protocol == "qlearning") { sgmarl::QlearningHelper ql; listRouting.Add(ql, 10); listRouting.Add(staticRouting, 0); }
    else if (protocol == "sgmarl" || protocol == "sgmarl_nobackup" || protocol == "sgmarl_noclass" || protocol == "dqn" || protocol == "mappo_mlp") {
        sgmarl::SgMarlHelper sg; listRouting.Add(sg, 10); listRouting.Add(staticRouting, 0);
    }
    else NS_FATAL_ERROR("Supported so far: olsr, aodv, rlsr, sgmarl");
    stack.SetRoutingHelper(listRouting);
    stack.Install(wirelessNodes); stack.Install(routers); stack.Install(controller);

    Ipv4AddressHelper ipv4;
    ipv4.SetBase("10.1.0.0", "255.255.0.0"); auto wirelessIfaces = ipv4.Assign(wirelessDevices);
    if (protocol == "sgmarl" || protocol == "sgmarl_nobackup") {
        TrafficControlHelper tch;
        tch.Uninstall(wirelessDevices);
        uint16_t handle = tch.SetRootQueueDisc("ns3::PrioQueueDisc", "Priomap",
                                               StringValue("2 2 1 1 0 0 0 0 2 2 1 1 0 0 0 0"));
        TrafficControlHelper::ClassIdList cid = tch.AddQueueDiscClasses(handle, 3, "ns3::QueueDiscClass");
        tch.AddChildQueueDisc(handle, cid[0], "ns3::CoDelQueueDisc", "MaxSize", StringValue("256p"));
        tch.AddChildQueueDisc(handle, cid[1], "ns3::CoDelQueueDisc", "MaxSize", StringValue("256p"));
        tch.AddChildQueueDisc(handle, cid[2], "ns3::CoDelQueueDisc", "MaxSize", StringValue("512p"));
        tch.Install(wirelessDevices);
    }

    ipv4.SetBase("10.2.1.0", "255.255.255.0"); auto ifGw0R0 = ipv4.Assign(dGw0R0);
    ipv4.SetBase("10.2.2.0", "255.255.255.0"); auto ifGw1R2 = ipv4.Assign(dGw1R2);
    ipv4.SetBase("10.2.3.0", "255.255.255.0"); auto ifR0R1  = ipv4.Assign(dR0R1);
    ipv4.SetBase("10.2.4.0", "255.255.255.0"); auto ifR1R2  = ipv4.Assign(dR1R2);
    ipv4.SetBase("10.2.5.0", "255.255.255.0"); ipv4.Assign(dR0Ctrl);

    Ipv4InterfaceContainer routerSinkIface; routerSinkIface.Add(ifGw0R0.Get(1));
    InstallTraffic(cfg, scenario, uavs, routers, routerSinkIface, warmupSec, durationSec, protocol != "sgmarl_noclass");
    if (protocol == "rlsr") {
        auto gwRlsr = gateways.Get(0)->GetObject<sgmarl::RlsrRouting>();
        if (gwRlsr) gwRlsr->SetWiredGatewayTarget(ifGw0R0.GetAddress(1), ifGw0R0.GetAddress(1), 2);
        double radioRange = 450.0;
        Simulator::Schedule(Seconds(0.5), &UpdateRlsrController, wirelessNodes, uavsCount,
                            wirelessIfaces, ifGw0R0.GetAddress(1), radioRange,
                            "ns3/contrib/sgmarl/controller/rlsr_bridge.py", durationSec);
    }
    else if (protocol == "qlearning") {
        std::vector<Ptr<Node>> wNodes;
        std::vector<Ipv4Address> wAddrs;
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            wNodes.push_back(wirelessNodes.Get(i));
            wAddrs.push_back(wirelessIfaces.GetAddress(i));
        }
        double radioRange = 450.0;
        std::string chanCsv = traceDir + "/channel_table.csv";
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            if (auto ql = wirelessNodes.Get(i)->GetObject<sgmarl::QlearningRouting>()) {
                ql->LoadChannelTable(chanCsv);
                ql->SetTopologyContext(wNodes, wAddrs, uavsCount, areaSide, radioRange);
                ql->SetWirelessInterface(1);
            }
        }
        if (auto gw0 = gateways.Get(0)->GetObject<sgmarl::QlearningRouting>()) {
            gw0->SetWiredGatewayTarget(ifGw0R0.GetAddress(1), ifGw0R0.GetAddress(1), 2);
        }
        if (auto gw1 = gateways.Get(1)->GetObject<sgmarl::QlearningRouting>()) {
            gw1->SetWiredGatewayTarget(ifGw0R0.GetAddress(1), ifGw1R2.GetAddress(1), 2);
        }
        staticRouting.GetStaticRouting(routers.Get(2)->GetObject<Ipv4>())
            ->AddHostRouteTo(ifGw0R0.GetAddress(1), ifR1R2.GetAddress(0), 2);
        staticRouting.GetStaticRouting(routers.Get(1)->GetObject<Ipv4>())
            ->AddHostRouteTo(ifGw0R0.GetAddress(1), ifR0R1.GetAddress(0), 1);
        Ipv4Address bcast("10.1.255.255");
        for (uint32_t u = 0; u < uavsCount; ++u) {
            UdpClientHelper qlHello(bcast, 50001);
            qlHello.SetAttribute("MaxPackets", UintegerValue(1000000));
            qlHello.SetAttribute("Interval", TimeValue(Seconds(0.5)));
            qlHello.SetAttribute("PacketSize", UintegerValue(40));
            auto hApp = qlHello.Install(uavs.Get(u));
            hApp.Start(Seconds(1.0 + 0.01 * u)); hApp.Stop(Seconds(durationSec - 1.0));
        }
    }
    else if (protocol == "sgmarl" || protocol == "sgmarl_nobackup" || protocol == "sgmarl_noclass" || protocol == "dqn" || protocol == "mappo_mlp") {
        if (modelPath.empty()) modelPath = "agent/checkpoints/sgmarl_actor_ts.pt";
        std::vector<Ptr<Node>> wNodes;
        std::vector<Ipv4Address> wAddrs;
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            wNodes.push_back(wirelessNodes.Get(i));
            wAddrs.push_back(wirelessIfaces.GetAddress(i));
        }
        double radioRange = 450.0;
        std::string chanCsv = traceDir + "/channel_table.csv";
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            auto sg = wirelessNodes.Get(i)->GetObject<sgmarl::SgMarlRouting>();
            if (sg) {
                if (!sg->LoadModel(modelPath)) NS_FATAL_ERROR("Could not load TorchScript model: " << modelPath);
                sg->LoadChannelTable(chanCsv);
                sg->SetTopologyContext(wNodes, wAddrs, uavsCount, areaSide, radioRange, 0.5);
                sg->SetWirelessInterface(1);
                sg->SetUseBackup(protocol == "sgmarl" || protocol == "sgmarl_noclass");
                sg->SetNodeFeatDim(modelPath.find("multi") != std::string::npos ? 16 : 12);
                sg->SetBreakCallback(&OnLinkBreakDetected);
            }
        }
        // Wired delivery from BOTH gateways to Router 0 sink (10.2.1.2)
        if (auto gw0 = gateways.Get(0)->GetObject<sgmarl::SgMarlRouting>())
            gw0->SetWiredGatewayTarget(ifGw0R0.GetAddress(1), ifGw0R0.GetAddress(1), 2);
        if (auto gw1 = gateways.Get(1)->GetObject<sgmarl::SgMarlRouting>())
            gw1->SetWiredGatewayTarget(ifGw0R0.GetAddress(1), ifGw1R2.GetAddress(1), 2);
        Ipv4StaticRoutingHelper srHelper;
        srHelper.GetStaticRouting(routers.Get(2)->GetObject<Ipv4>())
            ->AddHostRouteTo(ifGw0R0.GetAddress(1), ifR1R2.GetAddress(0), 2);
        srHelper.GetStaticRouting(routers.Get(1)->GetObject<Ipv4>())
            ->AddHostRouteTo(ifGw0R0.GetAddress(1), ifR0R1.GetAddress(0), 1);

        // Real wireless control overhead: 40 B Hello (0.5 s) + 64 B telemetry (1.0 s) per UAV
        PacketSinkHelper telemSink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 50000));
        auto tsApp = telemSink.Install(gateways.Get(0));
        tsApp.Start(Seconds(0.5)); tsApp.Stop(Seconds(durationSec));
        Ipv4Address bcast("10.1.255.255");
        for (uint32_t u = 0; u < uavsCount; ++u) {
            UdpClientHelper hello(bcast, 50001);
            hello.SetAttribute("MaxPackets", UintegerValue(1000000));
            hello.SetAttribute("Interval", TimeValue(Seconds(0.5)));
            hello.SetAttribute("PacketSize", UintegerValue(40));
            auto hApp = hello.Install(uavs.Get(u));
            hApp.Start(Seconds(1.0 + 0.01 * u)); hApp.Stop(Seconds(durationSec - 1.0));

            UdpClientHelper telem(wirelessIfaces.GetAddress(uavsCount), 50000);
            telem.SetAttribute("MaxPackets", UintegerValue(1000000));
            telem.SetAttribute("Interval", TimeValue(Seconds(1.0)));
            telem.SetAttribute("PacketSize", UintegerValue(64));
            auto tApp = telem.Install(uavs.Get(u));
            tApp.Start(Seconds(1.5 + 0.02 * u)); tApp.Stop(Seconds(durationSec - 1.0));
        }
        // Periodic actor weight push from GW0 every 30 s (real model file size in 1400 B chunks)
        uint64_t modelBytes = fs::exists(modelPath) ? fs::file_size(modelPath) : 160000;
        uint32_t chunks = std::max<uint32_t>(1, static_cast<uint32_t>((modelBytes + 1399) / 1400));
        for (double t = warmupSec; t < durationSec - 2.0; t += 30.0) {
            UdpClientHelper push(bcast, 50002);
            push.SetAttribute("MaxPackets", UintegerValue(chunks));
            push.SetAttribute("Interval", TimeValue(MilliSeconds(5)));
            push.SetAttribute("PacketSize", UintegerValue(1400));
            auto pApp = push.Install(gateways.Get(0));
            pApp.Start(Seconds(t)); pApp.Stop(Seconds(t + 2.0));
        }
    }

    if (exportTrace) {
        fs::create_directories(traceDir);
        std::ostringstream oss;
        oss << traceDir << "/mobility_seed" << seed << "_uavs" << uavsCount << "_speed" << static_cast<int>(maxSpeed) << ".csv";
        g_traceFile.open(oss.str());
        g_traceFile << "time_s,node_id,x,y,z,vx,vy,vz\n";
        Simulator::Schedule(Seconds(0.0), &LogMobilityTrace, uavs, traceInterval, durationSec);
    }

    Config::ConnectWithoutContext(
        "/NodeList/" + std::to_string(routers.Get(0)->GetId()) + "/ApplicationList/*/$ns3::PacketSink/RxWithAddresses",
        MakeCallback(&OnSinkRxWithAddresses));
    if (failUav >= 0 && static_cast<uint32_t>(failUav) < uavs.GetN())
    {
        Simulator::Schedule(Seconds(failTimeSec), &ForceUavLinkBreak, uavs.Get(failUav), static_cast<uint32_t>(failUav));
    }
    Config::ConnectWithoutContext("/NodeList/*/$ns3::Ipv4L3Protocol/Drop", MakeCallback(&OnIpDrop));
    Config::Connect("/NodeList/*/$ns3::ArpL3Protocol/Drop", MakeCallback(&OnArpDropCtx));
    Config::Connect("/NodeList/*/$ns3::TrafficControlLayer/RootQueueDiscList/*/Drop", MakeCallback(&OnQdiscDropCtx));
    Config::ConnectWithoutContext("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Phy/PhyRxDrop", MakeCallback(&OnPhyRxDrop));
    FlowMonitorHelper flowmon; Ptr<FlowMonitor> monitor = flowmon.InstallAll();
    for (double tt = 30.0; tt < durationSec; tt += 30.0) {
        Simulator::Schedule(Seconds(tt), [tt]() { std::cout << "  [TICK] t=" << tt << "s" << std::endl; });
    }
    Simulator::Stop(Seconds(durationSec)); Simulator::Run();
    if (g_traceFile.is_open()) g_traceFile.close();

    monitor->CheckForLostPackets();
    auto classifier = DynamicCast<Ipv4FlowClassifier>(flowmon.GetClassifier());
    uint64_t totalTx = 0, totalRx = 0, totalRxBytes = 0; double totalDelay = 0.0;
    std::vector<double> flowThr; double activeDur = std::max(1.0, durationSec - warmupSec);
    struct ClassAcc { uint64_t tx = 0, rx = 0, met = 0; double delaySum = 0.0, deadlineMs = 0.0; };
    std::map<std::string, ClassAcc> classStats;
    uint64_t totalMetDeadline = 0;
    for (const auto& kv : monitor->GetFlowStats()) {
        uint16_t dport = classifier->FindFlow(kv.first).destinationPort;
        if (dport < 10000 || dport >= 50000) continue;
        totalTx += kv.second.txPackets; totalRx += kv.second.rxPackets;
        totalRxBytes += kv.second.rxBytes; totalDelay += kv.second.delaySum.GetSeconds();
        flowThr.push_back((kv.second.rxBytes * 8.0) / (activeDur * 1000.0));
        auto t = classifier->FindFlow(kv.first);
        double fpdr = kv.second.txPackets > 0 ? 100.0 * kv.second.rxPackets / kv.second.txPackets : 0.0;
        std::cout << "  [FLOW] src=" << t.sourceAddress << " dport=" << dport
                  << " tx=" << kv.second.txPackets << " rx=" << kv.second.rxPackets
                  << " pdr=" << fpdr << "%" << std::endl;
        auto metaIt = g_flowMeta.find(dport);
        if (metaIt != g_flowMeta.end()) {
            double dlSec = metaIt->second.deadlineMs / 1000.0;
            uint64_t met = 0;
            const auto& hist = kv.second.delayHistogram;
            for (uint32_t b = 0; b < hist.GetNBins(); ++b) {
                if (hist.GetBinStart(b) + hist.GetBinWidth(b) <= dlSec + 1e-9) {
                    met += hist.GetBinCount(b);
                }
            }
            totalMetDeadline += met;
            auto& cs = classStats[metaIt->second.cls];
            cs.tx += kv.second.txPackets;
            cs.rx += kv.second.rxPackets;
            cs.met += met;
            cs.delaySum += kv.second.delaySum.GetSeconds();
            cs.deadlineMs = metaIt->second.deadlineMs;
        }
    }
    double pdr = totalTx > 0 ? static_cast<double>(totalRx) / totalTx : 0.0;
    double avgDelayMs = totalRx > 0 ? (totalDelay / totalRx) * 1000.0 : 0.0;
    double thrKbps = (totalRxBytes * 8.0) / (activeDur * 1000.0);
    double jain = 0.0;
    if (!flowThr.empty()) {
        double s = std::accumulate(flowThr.begin(), flowThr.end(), 0.0), s2 = 0.0;
        for (double v : flowThr) s2 += v * v;
        if (s2 > 0.0) jain = (s * s) / (flowThr.size() * s2);
    }

    if (outputCsv.empty()) outputCsv = "results/raw/stage2_" + protocol + ".csv";
    fs::path outPath(outputCsv);
    if (outPath.has_parent_path()) fs::create_directories(outPath.parent_path());
    bool writeHdr = !fs::exists(outPath) || fs::file_size(outPath) == 0;
    std::ofstream csv(outputCsv, std::ios::app);
    if (writeHdr) csv << "method,uavs,speed_mps,scenario,seed,tx_packets,rx_packets,pdr,avg_delay_ms,throughput_kbps,packet_loss_rate,control_packets,control_bytes,jains_fairness,recovery_time_ms,deadline_success_rate\n";
    csv << protocol << "," << uavsCount << "," << maxSpeed << "," << scenario << "," << seed << ","
        << totalTx << "," << totalRx << "," << std::fixed << std::setprecision(5) << pdr << ","
        << avgDelayMs << "," << thrKbps << "," << (1.0 - pdr) << "," << g_ctrlStats.controlPackets << ","
        << g_ctrlStats.controlBytes << "," << jain << "," << (g_recoveryStats.recoveryMs.empty() ? 0.0 : std::accumulate(g_recoveryStats.recoveryMs.begin(), g_recoveryStats.recoveryMs.end(), 0.0) / g_recoveryStats.recoveryMs.size()) << "," << (totalTx > 0 ? static_cast<double>(totalMetDeadline) / totalTx : 0.0) << "\n";
    csv.close();
    std::cout << "[RUN DONE] protocol=" << protocol << " uavs=" << uavsCount << " speed=" << maxSpeed
              << " | PDR=" << (pdr * 100.0) << "% | Delay=" << avgDelayMs << " ms | CtrlBytes=" << g_ctrlStats.controlBytes
              << " | DeadlineSR=" << (totalTx > 0 ? 100.0 * totalMetDeadline / totalTx : 0.0) << "%" << std::endl;
    for (const auto& ckv : classStats) {
        const auto& cs = ckv.second;
        double cpdr = cs.tx > 0 ? 100.0 * cs.rx / cs.tx : 0.0;
        double cdsr = cs.tx > 0 ? 100.0 * cs.met / cs.tx : 0.0;
        double cdly = cs.rx > 0 ? 1000.0 * cs.delaySum / cs.rx : 0.0;
        std::cout << "  [QOS CLASS] " << ckv.first << " (dl=" << cs.deadlineMs << "ms)"
                  << " pdr=" << cpdr << "% avgDelay=" << cdly << "ms deadlineSR=" << cdsr << "%" << std::endl;
    }
    if (protocol == "sgmarl" || protocol == "sgmarl_nobackup" || protocol == "sgmarl_noclass" || protocol == "dqn" || protocol == "mappo_mlp") {
        uint64_t inf = 0, dnr = 0, dttl = 0, th = 0, tm = 0;
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            if (auto sg = wirelessNodes.Get(i)->GetObject<sgmarl::SgMarlRouting>()) {
                inf += sg->GetInferenceCount(); dnr += sg->GetDroppedNoRoute();
                dttl += sg->GetDroppedTtl(); th += sg->GetTagHits(); tm += sg->GetTagMisses();
            }
        }
        uint64_t mf = 0, rs = 0, rq = 0, rf = 0;
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            if (auto sg = wirelessNodes.Get(i)->GetObject<sgmarl::SgMarlRouting>()) {
                mf += sg->GetMacFailures(); rs += sg->GetRepairSuccess();
                rq += sg->GetRepairRequery(); rf += sg->GetRepairFailed();
            }
        }
        double avgRec = g_recoveryStats.recoveryMs.empty() ? 0.0 :
            std::accumulate(g_recoveryStats.recoveryMs.begin(), g_recoveryStats.recoveryMs.end(), 0.0) / g_recoveryStats.recoveryMs.size();
        std::cout << "  [SGMARL DIAG] inferences=" << inf << " tagHits=" << th << " tagMisses=" << tm
                  << " dropNoRoute=" << dnr << " dropTtl=" << dttl << std::endl;
        std::cout << "  [STAGE7 REPAIR] macFailures=" << mf << " backupUsed=" << rs
                  << " requeryUsed=" << rq << " repairFailed=" << rf
                  << " avgRecoveryMs=" << avgRec << " (samples=" << g_recoveryStats.recoveryMs.size() << ")" << std::endl;
        std::map<int, uint64_t> allReasons;
        for (uint32_t i = 0; i < wirelessNodes.GetN(); ++i) {
            if (auto sg = wirelessNodes.Get(i)->GetObject<sgmarl::SgMarlRouting>()) {
                for (const auto& rkv : sg->GetDropReasons()) allReasons[rkv.first] += rkv.second;
            }
        }
        std::cout << "  [LAYER DROPS] ipDrop=" << g_layerDrops.ipDrop
                  << " arpDrop=" << g_layerDrops.arpDrop
                  << " qdiscDrop=" << g_layerDrops.qdiscDrop
                  << " phyRxDrop=" << g_layerDrops.phyRxDrop << std::endl;
    for (const auto& kv : g_arpDropByCtx) {
        if (kv.second >= 100) std::cout << "  [ARP DROP NODE] " << kv.first << " count=" << kv.second << std::endl;
    }
    for (const auto& kv : g_qdiscDropByCtx) {
        if (kv.second >= 100) std::cout << "  [QDISC DROP NODE] " << kv.first << " count=" << kv.second << std::endl;
    }
        std::cout << "  [MAC DROP REASONS]";
        for (const auto& rkv : allReasons) std::cout << " reason" << rkv.first << "=" << rkv.second;
        std::cout << std::endl;
    }
    for (const auto& kv : g_ctrlStats.ctrlByPort) std::cout << "  [CTRL PORT " << kv.first << "] pkts=" << kv.second.first << " bytes=" << kv.second.second << std::endl;
    Simulator::Destroy();
    return 0;
}
