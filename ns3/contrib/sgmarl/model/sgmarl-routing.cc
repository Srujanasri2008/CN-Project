#include "ns3/ipv4-l3-protocol.h"
#include "ns3/llc-snap-header.h"
#include "ns3/simulator.h"
#include "ns3/udp-header.h"
#include "ns3/wifi-net-device.h"
#include <torch/script.h>
#include <ATen/Parallel.h>

#include "sgmarl-routing.h"
#include "ns3/ipv4-route.h"
#include "ns3/log.h"
#include "ns3/mobility-model.h"
#include "ns3/simulator.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>

namespace ns3 {
namespace sgmarl {

NS_LOG_COMPONENT_DEFINE("SgMarlRouting");
NS_OBJECT_ENSURE_REGISTERED(SgMarlRouting);

struct TorchActorImpl
{
    torch::jit::script::Module module;
};

namespace {
std::mutex g_modelCacheMutex;
std::map<std::string, std::shared_ptr<TorchActorImpl>> g_modelCache;
} // namespace

SgMarlRouting::SgMarlRouting()
    : m_wirelessIface(1),
      m_nUavs(10),
      m_areaSide(1500.0),
      m_radioRange(450.0),
      m_minLinkLifetime(0.5),
      m_useBackup(false),
      m_droppedNoRoute(0),
      m_droppedTtl(0),
      m_tagHits(0),
      m_tagMisses(0),
      m_inferenceCount(0),
      m_totalInferenceMs(0.0),
      m_macCallbackAttached(false),
      m_macFailures(0),
      m_repairSuccess(0),
      m_repairRequery(0),
      m_repairFailed(0)
{
}

SgMarlRouting::~SgMarlRouting() = default;

TypeId
SgMarlRouting::GetTypeId()
{
    static TypeId tid = TypeId("ns3::sgmarl::SgMarlRouting")
                            .SetParent<Ipv4RoutingProtocol>()
                            .SetGroupName("SgMarl")
                            .AddConstructor<SgMarlRouting>();
    return tid;
}

bool
SgMarlRouting::LoadModel(const std::string& modelPath)
{
    std::lock_guard<std::mutex> lock(g_modelCacheMutex);
    auto it = g_modelCache.find(modelPath);
    if (it != g_modelCache.end())
    {
        m_actor = it->second;
        return true;
    }
    try
    {
        auto impl = std::make_shared<TorchActorImpl>();
        at::set_num_threads(1);
        impl->module = torch::jit::load(modelPath, torch::kCPU);
        impl->module.eval();
        g_modelCache[modelPath] = impl;
        m_actor = impl;
        return true;
    }
    catch (const c10::Error& e)
    {
        NS_LOG_ERROR("Failed to load TorchScript model " << modelPath << ": " << e.what());
        return false;
    }
}

void
SgMarlRouting::LoadChannelTable(const std::string& csvPath)
{
    m_neighborTable.LoadChannelTable(csvPath);
}

void
SgMarlRouting::SetTopologyContext(const std::vector<Ptr<Node>>& wirelessNodes,
                                  const std::vector<Ipv4Address>& wirelessAddrs,
                                  uint32_t nUavs,
                                  double areaSide,
                                  double radioRange,
                                  double minLinkLifetime)
{
    m_wirelessNodes = wirelessNodes;
    m_wirelessAddrs = wirelessAddrs;
    m_nUavs = nUavs;
    m_areaSide = std::max(1.0, areaSide);
    m_radioRange = radioRange;
    m_minLinkLifetime = minLinkLifetime;
}

void
SgMarlRouting::SetWirelessInterface(uint32_t iface)
{
    m_wirelessIface = iface;
    AttachWifiMacCallback();
}

void
SgMarlRouting::SetWiredGatewayTarget(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface)
{
    m_wiredTargets[dst] = {nextHop, outIface};
}

void
SgMarlRouting::SetUseBackup(bool enable)
{
    m_useBackup = enable;
}

double
SgMarlRouting::GetAvgInferenceTimeMs() const
{
    return m_inferenceCount > 0 ? (m_totalInferenceMs / static_cast<double>(m_inferenceCount)) : 0.0;
}

int32_t
SgMarlRouting::FindSelfIndex() const
{
    if (!m_ipv4)
    {
        return -1;
    }
    Ptr<Node> self = m_ipv4->GetObject<Node>();
    for (size_t i = 0; i < m_wirelessNodes.size(); ++i)
    {
        if (m_wirelessNodes[i] == self)
        {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

Ptr<Ipv4Route>
SgMarlRouting::MakeRoute(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface) const
{
    Ptr<Ipv4Route> route = Create<Ipv4Route>();
    route->SetDestination(dst);
    route->SetGateway(nextHop);
    route->SetSource(m_ipv4->GetAddress(outIface, 0).GetLocal());
    route->SetOutputDevice(m_ipv4->GetNetDevice(outIface));
    return route;
}

static uint8_t
TosToClass(uint8_t tos)
{
    if (tos >= 0xA0) return 0; // emergency / disease alert
    if (tos >= 0x78) return 1; // voice
    if (tos >= 0x50) return 2; // video
    if (tos >= 0x20) return 1; // soil/temp sensor
    return 3;                  // bulk / crop image
}

bool
SgMarlRouting::SelectNextHop(Ipv4Address dst,
                             uint64_t visitedMask,
                             uint8_t trafficClass,
                             Ipv4Address& outPrimary,
                             Ipv4Address& outBackup)
{
    outPrimary = Ipv4Address::GetAny();
    outBackup = Ipv4Address::GetAny();

    if (!m_actor || m_wirelessNodes.empty())
    {
        return false;
    }
    int32_t u = FindSelfIndex();
    if (u < 0)
    {
        return false;
    }

    const size_t n = m_wirelessNodes.size();
    std::vector<Vector> pos(n);
    std::vector<Vector> vel(n);
    for (size_t i = 0; i < n; ++i)
    {
        Ptr<MobilityModel> mob = m_wirelessNodes[i]->GetObject<MobilityModel>();
        if (mob)
        {
            pos[i] = mob->GetPosition();
            vel[i] = mob->GetVelocity();
        }
    }

    // Resolve destination index/position (if wired sink, target nearest ground gateway)
    int32_t dstIdx = -1;
    for (size_t i = 0; i < m_wirelessAddrs.size(); ++i)
    {
        if (m_wirelessAddrs[i] == dst)
        {
            dstIdx = static_cast<int32_t>(i);
            break;
        }
    }
    Vector dstPos;
    if (dstIdx >= 0)
    {
        dstPos = pos[dstIdx];
    }
    else
    {
        double bestD = std::numeric_limits<double>::max();
        size_t bestGw = std::min<size_t>(m_nUavs, n - 1);
        for (size_t g = m_nUavs; g < n; ++g)
        {
            double d = CalculateDistance(pos[u], pos[g]);
            if (d < bestD)
            {
                bestD = d;
                bestGw = g;
            }
        }
        dstPos = pos[bestGw];
    }

    // 1. Build node_x: (N, 12) matching agent/train.py exactly
    torch::Tensor nodeX = torch::zeros({static_cast<int64_t>(n), static_cast<int64_t>(m_nodeFeatDim)}, torch::kFloat32);
    auto nx = nodeX.accessor<float, 2>();
    for (size_t i = 0; i < n; ++i)
    {
        float spd = static_cast<float>(std::min(1.0, vel[i].GetLength() / 35.0));
        float isGw = (i >= m_nUavs) ? 1.0f : 0.0f;
        nx[i][0] = static_cast<float>(pos[i].x / m_areaSide);
        nx[i][1] = static_cast<float>(pos[i].y / m_areaSide);
        nx[i][2] = static_cast<float>(pos[i].z / m_areaSide);
        nx[i][3] = spd;
        // 4..7: per-class queue lengths (0.0 in Stage 6 single-class; populated in Stage 8)
        nx[i][8] = static_cast<float>(dstPos.x / m_areaSide);
        nx[i][9] = static_cast<float>(dstPos.y / m_areaSide);
        nx[i][10] = static_cast<float>(dstPos.z / m_areaSide);
        float dlNorm = (m_nodeFeatDim >= 16)
                           ? (trafficClass == 0 ? 0.1f : (trafficClass == 1 ? 0.15f : (trafficClass == 2 ? 0.25f : 1.0f)))
                           : 1.0f;
        nx[i][11] = std::max(dlNorm, isGw);
        if (m_nodeFeatDim >= 16)
        {
            nx[i][12 + std::min<uint8_t>(3, trafficClass)] = 1.0f;
        }
    }

    // 2. Build 1-hop graph edges: edge_index (2, E), edge_attr (E, 5)
    std::vector<int64_t> edgesU;
    std::vector<int64_t> edgesV;
    std::vector<float> edgesAttr;
    edgesU.reserve(n * 4);
    edgesV.reserve(n * 4);
    edgesAttr.reserve(n * 20);

    for (size_t i = 0; i < n; ++i)
    {
        double dIDst = CalculateDistance(pos[i], dstPos);
        for (size_t j = 0; j < n; ++j)
        {
            if (i == j)
            {
                continue;
            }
            double dist = CalculateDistance(pos[i], pos[j]);
            if (dist > m_radioRange)
            {
                continue;
            }
            double prob = m_neighborTable.LookupSuccessProb(dist, m_radioRange);
            double tIj = NeighborTable::PredictLinkLifetime(pos[i], vel[i], pos[j], vel[j], m_radioRange);
            double prog = std::clamp((dIDst - CalculateDistance(pos[j], dstPos)) / m_areaSide + 0.5, 0.0, 1.0);
            float isDst = ((dstIdx >= 0) ? (static_cast<int32_t>(j) == dstIdx) : (j >= m_nUavs)) ? 1.0f : 0.0f;
            edgesU.push_back(static_cast<int64_t>(i));
            edgesV.push_back(static_cast<int64_t>(j));
            edgesAttr.push_back(static_cast<float>(prob));
            edgesAttr.push_back(static_cast<float>(std::min(1.0, tIj / 30.0)));
            edgesAttr.push_back(0.0f); // queue_j
            edgesAttr.push_back(static_cast<float>(prog));
            edgesAttr.push_back(isDst);
        }
    }

    // Guard against 0-edge graph (avoids TorchScript traced 0-edge branch)
    if (edgesU.empty())
    {
        return false;
    }

    // 3. Build candidate tensors for node u: (N-1)
    const int64_t nCand = static_cast<int64_t>(n) - 1;
    torch::Tensor candSrc = torch::full({nCand}, static_cast<int64_t>(u), torch::kLong);
    torch::Tensor candDst = torch::empty({nCand}, torch::kLong);
    torch::Tensor candEf = torch::zeros({nCand, 5}, torch::kFloat32);
    torch::Tensor candMask = torch::zeros({nCand}, torch::kBool);

    auto cd = candDst.accessor<int64_t, 1>();
    auto cef = candEf.accessor<float, 2>();
    auto cm = candMask.accessor<bool, 1>();

    double dUDst = CalculateDistance(pos[u], dstPos);
    int64_t validCount = 0;
    int64_t k = 0;
    for (size_t j = 0; j < n; ++j)
    {
        if (static_cast<int32_t>(j) == u)
        {
            continue;
        }
        double dist = CalculateDistance(pos[u], pos[j]);
        bool inNbr = (dist <= m_radioRange) && !m_neighborTable.IsMarkedDown(m_wirelessAddrs[j]);
        double prob = inNbr ? m_neighborTable.LookupSuccessProb(dist, m_radioRange) : 0.0;
        double tIj = inNbr ? NeighborTable::PredictLinkLifetime(pos[u], vel[u], pos[j], vel[j], m_radioRange) : 0.0;
        double prog = std::clamp((dUDst - CalculateDistance(pos[j], dstPos)) / m_areaSide + 0.5, 0.0, 1.0);
        bool isDst = (dstIdx >= 0) ? (static_cast<int32_t>(j) == dstIdx) : (j >= m_nUavs);
        bool visited = (j < 64) && ((visitedMask & (uint64_t(1) << j)) != 0);
        bool valid = inNbr && (tIj >= m_minLinkLifetime || isDst) && !visited;

        cd[k] = static_cast<int64_t>(j);
        cef[k][0] = static_cast<float>(prob);
        cef[k][1] = static_cast<float>(std::min(1.0, tIj / 30.0));
        cef[k][2] = 0.0f;
        cef[k][3] = static_cast<float>(prog);
        cef[k][4] = isDst ? 1.0f : 0.0f;
        cm[k] = valid;
        if (valid)
        {
            validCount++;
        }
        k++;
    }

    if (validCount == 0)
    {
        return false;
    }

    const int64_t nEdges = static_cast<int64_t>(edgesU.size());
    torch::Tensor edgeIndex = torch::empty({2, nEdges}, torch::kLong);
    auto ei = edgeIndex.accessor<int64_t, 2>();
    for (int64_t e = 0; e < nEdges; ++e)
    {
        ei[0][e] = edgesU[e];
        ei[1][e] = edgesV[e];
    }
    torch::Tensor edgeAttr = torch::from_blob(edgesAttr.data(), {nEdges, 5}, torch::kFloat32).clone();

    // 4. LibTorch forward pass
    auto t0 = std::chrono::steady_clock::now();
    torch::NoGradGuard noGrad;
    std::vector<torch::jit::IValue> inputs = {nodeX, edgeIndex, edgeAttr, candSrc, candDst, candEf, candMask};
    torch::Tensor logits = m_actor->module.forward(inputs).toTensor().to(torch::kCPU);
    auto t1 = std::chrono::steady_clock::now();

    m_inferenceCount++;
    m_totalInferenceMs += std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto lg = logits.accessor<float, 1>();
    int64_t bestIdx = -1;
    int64_t secondIdx = -1;
    float bestVal = -std::numeric_limits<float>::infinity();
    float secondVal = -std::numeric_limits<float>::infinity();

    for (int64_t c = 0; c < nCand; ++c)
    {
        if (!cm[c])
        {
            continue;
        }
        float v = lg[c];
        if (v > bestVal)
        {
            secondVal = bestVal;
            secondIdx = bestIdx;
            bestVal = v;
            bestIdx = c;
        }
        else if (v > secondVal)
        {
            secondVal = v;
            secondIdx = c;
        }
    }

    if (bestIdx < 0)
    {
        return false;
    }
    outPrimary = m_wirelessAddrs[static_cast<size_t>(cd[bestIdx])];
    if (secondIdx >= 0)
    {
        outBackup = m_wirelessAddrs[static_cast<size_t>(cd[secondIdx])];
    }
    return true;
}

Ptr<Ipv4Route>
SgMarlRouting::RouteOutput(Ptr<Packet> p,
                           const Ipv4Header& header,
                           Ptr<NetDevice> oif,
                           Socket::SocketErrno& sockerr)
{
    Ipv4Address dst = header.GetDestination();
    auto wt = m_wiredTargets.find(dst);
    if (wt != m_wiredTargets.end())
    {
        sockerr = Socket::ERROR_NOTERROR;
        return MakeRoute(dst, wt->second.first, wt->second.second);
    }

    if (dst.IsBroadcast() || dst == Ipv4Address("10.1.255.255"))
    {
        sockerr = Socket::ERROR_NOTERROR;
        return MakeRoute(dst, dst, m_wirelessIface);
    }
    if (dst.IsMulticast() || dst.IsLocalMulticast())
    {
        sockerr = Socket::ERROR_NOROUTETOHOST;
        return nullptr;
    }

    int32_t selfIdx = FindSelfIndex();
    BackupTag tag;
    if (p && p->PeekPacketTag(tag))
    {
        p->RemovePacketTag(tag);
    }
    if (selfIdx >= 0)
    {
        tag.MarkVisited(static_cast<uint32_t>(selfIdx));
    }

    Ipv4Address primary, backup;
    if (!SelectNextHop(dst, tag.GetVisitedMask(), TosToClass(header.GetTos()), primary, backup))
    {
        m_droppedNoRoute++;
        sockerr = Socket::ERROR_NOROUTETOHOST;
        return nullptr;
    }

    if (p)
    {
        tag.SetPrimary(primary);
        tag.SetBackup(backup);
        tag.SetHopCount(1);
        p->AddPacketTag(tag);
    }
    sockerr = Socket::ERROR_NOTERROR;
    return MakeRoute(dst, primary, m_wirelessIface);
}

bool
SgMarlRouting::RouteInput(Ptr<const Packet> p,
                          const Ipv4Header& header,
                          Ptr<const NetDevice> idev,
                          const UnicastForwardCallback& ucb,
                          const MulticastForwardCallback& mcb,
                          const LocalDeliverCallback& lcb,
                          const ErrorCallback& ecb)
{
    uint32_t iif = m_ipv4->GetInterfaceForDevice(idev);
    Ipv4Address dst = header.GetDestination();

    if (m_ipv4->IsDestinationAddress(dst, iif))
    {
        lcb(p, header, iif);
        return true;
    }

    if (dst.IsBroadcast() || dst.IsMulticast() || dst.IsLocalMulticast())
    {
        return false;
    }

    auto wt = m_wiredTargets.find(dst);
    if (wt != m_wiredTargets.end())
    {
        ucb(MakeRoute(dst, wt->second.first, wt->second.second), p, header);
        return true;
    }

    BackupTag tag;
    bool hadTag = p->PeekPacketTag(tag);
    if (hadTag) { m_tagHits++; } else { m_tagMisses++; }
    if (hadTag && tag.GetHopCount() >= 32)
    {
        m_droppedTtl++;
        return false;
    }

    int32_t selfIdx = FindSelfIndex();
    if (selfIdx >= 0)
    {
        tag.MarkVisited(static_cast<uint32_t>(selfIdx));
    }

    Ipv4Address primary, backup;
    if (!SelectNextHop(dst, tag.GetVisitedMask(), TosToClass(header.GetTos()), primary, backup))
    {
        m_droppedNoRoute++;
        return false;
    }

    Ptr<Packet> fwdPkt = p->Copy();
    if (hadTag)
    {
        BackupTag oldTag;
        fwdPkt->RemovePacketTag(oldTag);
    }
    tag.SetPrimary(primary);
    tag.SetBackup(backup);
    tag.SetHopCount(static_cast<uint8_t>(tag.GetHopCount() + 1));
    fwdPkt->AddPacketTag(tag);

    ucb(MakeRoute(dst, primary, m_wirelessIface), fwdPkt, header);
    return true;
}

void SgMarlRouting::NotifyInterfaceUp(uint32_t) {}
void SgMarlRouting::NotifyInterfaceDown(uint32_t) {}
void SgMarlRouting::NotifyAddAddress(uint32_t, Ipv4InterfaceAddress) {}
void SgMarlRouting::NotifyRemoveAddress(uint32_t, Ipv4InterfaceAddress) {}

void
SgMarlRouting::SetIpv4(Ptr<Ipv4> ipv4)
{
    m_ipv4 = ipv4;
}

void
SgMarlRouting::PrintRoutingTable(Ptr<OutputStreamWrapper> stream, Time::Unit) const
{
    *stream->GetStream() << "SgMarlRouting (inferences=" << m_inferenceCount
                         << ", dropped=" << GetDroppedCount() << ")\n";
}


void
SgMarlRouting::AttachWifiMacCallback()
{
    if (m_macCallbackAttached || !m_ipv4)
    {
        return;
    }
    if (m_wirelessIface >= m_ipv4->GetNInterfaces())
    {
        return;
    }
    Ptr<NetDevice> dev = m_ipv4->GetNetDevice(m_wirelessIface);
    Ptr<WifiNetDevice> wifi = DynamicCast<WifiNetDevice>(dev);
    if (!wifi)
    {
        return;
    }
    Ptr<WifiMac> mac = wifi->GetMac();
    if (!mac)
    {
        return;
    }
    mac->TraceConnectWithoutContext("DroppedMpdu",
                                    MakeCallback(&SgMarlRouting::NotifyTxError, this));
    m_macCallbackAttached = true;
}

void
SgMarlRouting::NotifyTxError(WifiMacDropReason reason, Ptr<const WifiMpdu> mpdu)
{
    m_dropReasons[static_cast<int>(reason)]++;
    if (reason != WIFI_MAC_DROP_REACHED_RETRY_LIMIT || !mpdu || !m_ipv4)
    {
        return;
    }
    Ptr<const Packet> origPkt = mpdu->GetPacket();
    if (!origPkt)
    {
        return;
    }
    Ptr<Packet> pkt = origPkt->Copy();
    LlcSnapHeader llc;
    if (!pkt->PeekHeader(llc) || llc.GetType() != 0x0800)
    {
        return;
    }
    pkt->RemoveHeader(llc);

    Ipv4Header ipHdr;
    if (!pkt->PeekHeader(ipHdr))
    {
        return;
    }
    pkt->RemoveHeader(ipHdr);

    BackupTag tag;
    if (!pkt->PeekPacketTag(tag))
    {
        return;
    }

    m_macFailures++;

    // Notify recovery-time tracker for data flows (UDP port 10000..49999)
    if (m_breakCallback && ipHdr.GetProtocol() == 17)
    {
        UdpHeader udpHdr;
        if (pkt->PeekHeader(udpHdr))
        {
            uint16_t dport = udpHdr.GetDestinationPort();
            if (dport >= 10000 && dport < 50000)
            {
                m_breakCallback(ipHdr.GetSource(), dport);
            }
        }
    }

    // Ablation mode: backup repair disabled
    if (!m_useBackup)
    {
        m_repairFailed++;
        return;
    }

    Ipv4Address failedHop = tag.GetPrimary();
    if (failedHop != Ipv4Address::GetAny())
    {
        Time now = Simulator::Now();
        auto& streak = m_failStreaks[failedHop];
        if (now - streak.second > MilliSeconds(500))
        {
            streak.first = 1;
        }
        else
        {
            streak.first++;
        }
        streak.second = now;
        if (streak.first >= 3)
        {
            bool isGateway = false;
            for (size_t idx = m_nUavs; idx < m_wirelessAddrs.size(); ++idx)
            {
                if (m_wirelessAddrs[idx] == failedHop)
                {
                    isGateway = true;
                    break;
                }
            }
            if (!isGateway)
            {
                m_neighborTable.MarkDown(failedHop, MilliSeconds(250));
            }
            streak.first = 0;
        }
    }

    uint8_t retries = tag.GetRetryCount();
    if (retries >= 3)
    {
        m_repairFailed++;
        return;
    }

    Ipv4Address repairHop = Ipv4Address::GetAny();
    Ipv4Address nextBackup = Ipv4Address::GetAny();
    Ipv4Address storedBackup = tag.GetBackup();

    if (storedBackup != Ipv4Address::GetAny() && storedBackup != failedHop &&
        !m_neighborTable.IsMarkedDown(storedBackup))
    {
        repairHop = storedBackup;
        m_repairSuccess++;
    }
    else
    {
        if (SelectNextHop(ipHdr.GetDestination(), tag.GetVisitedMask(), TosToClass(ipHdr.GetTos()), repairHop, nextBackup) &&
            repairHop != Ipv4Address::GetAny() && repairHop != failedHop)
        {
            m_repairRequery++;
        }
        else
        {
            m_repairFailed++;
            return;
        }
    }

    BackupTag oldTag;
    pkt->RemovePacketTag(oldTag);
    tag.SetPrimary(repairHop);
    tag.SetBackup(nextBackup);
    tag.SetRetryCount(retries + 1);
    pkt->AddPacketTag(tag);

    Simulator::ScheduleNow(&SgMarlRouting::DoRepairForward, this, pkt, ipHdr, repairHop);
}

void
SgMarlRouting::DoRepairForward(Ptr<Packet> pkt, Ipv4Header ipHdr, Ipv4Address nextHop)
{
    if (!m_ipv4)
    {
        return;
    }
    Ptr<Ipv4L3Protocol> l3 = m_ipv4->GetObject<Ipv4L3Protocol>();
    if (!l3)
    {
        return;
    }
    Ptr<Ipv4Route> route = MakeRoute(ipHdr.GetDestination(), nextHop, m_wirelessIface);
    l3->SendWithHeader(pkt, ipHdr, route);
}

} // namespace sgmarl
} // namespace ns3
