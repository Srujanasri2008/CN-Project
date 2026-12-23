#include "qlearning-routing.h"
#include "ns3/ipv4-route.h"
#include "ns3/log.h"
#include "ns3/mobility-model.h"
#include "ns3/net-device.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ns3 {
namespace sgmarl {

NS_LOG_COMPONENT_DEFINE("QlearningRouting");
NS_OBJECT_ENSURE_REGISTERED(QlearningRouting);

QlearningRouting::QlearningRouting() = default;

TypeId
QlearningRouting::GetTypeId()
{
    static TypeId tid = TypeId("ns3::sgmarl::QlearningRouting")
                            .SetParent<Ipv4RoutingProtocol>()
                            .SetGroupName("SgMarl")
                            .AddConstructor<QlearningRouting>();
    return tid;
}

void QlearningRouting::LoadChannelTable(const std::string& csvPath)
{
    m_neighborTable.LoadChannelTable(csvPath);
}

void
QlearningRouting::SetTopologyContext(const std::vector<Ptr<Node>>& wirelessNodes,
                                     const std::vector<Ipv4Address>& wirelessAddrs,
                                     uint32_t nUavs,
                                     double areaSide,
                                     double radioRange)
{
    m_wirelessNodes = wirelessNodes;
    m_wirelessAddrs = wirelessAddrs;
    m_nUavs = nUavs;
    m_areaSide = areaSide;
    m_radioRange = radioRange;
}

void QlearningRouting::SetWirelessInterface(uint32_t iface) { m_wirelessIface = iface; }

void
QlearningRouting::SetWiredGatewayTarget(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface)
{
    m_wiredTargets[dst] = {nextHop, outIface};
}

Ptr<Ipv4Route>
QlearningRouting::MakeRoute(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface) const
{
    Ptr<Ipv4Route> rt = Create<Ipv4Route>();
    rt->SetDestination(dst);
    rt->SetGateway(nextHop);
    rt->SetSource(m_ipv4->GetAddress(outIface, 0).GetLocal());
    rt->SetOutputDevice(m_ipv4->GetNetDevice(outIface));
    return rt;
}

int32_t
QlearningRouting::FindSelfIndex() const
{
    if (!m_ipv4) return -1;
    Ptr<Node> me = m_ipv4->GetObject<Node>();
    for (size_t i = 0; i < m_wirelessNodes.size(); ++i)
    {
        if (m_wirelessNodes[i] == me) return static_cast<int32_t>(i);
    }
    return -1;
}

bool
QlearningRouting::SelectNextHop(Ipv4Address dst, uint64_t visitedMask, Ipv4Address& outNext)
{
    int32_t u = FindSelfIndex();
    const size_t n = m_wirelessNodes.size();
    if (u < 0 || n == 0) return false;

    std::vector<Vector> pos(n), vel(n);
    for (size_t i = 0; i < n; ++i)
    {
        if (auto mob = m_wirelessNodes[i]->GetObject<MobilityModel>())
        {
            pos[i] = mob->GetPosition();
            vel[i] = mob->GetVelocity();
        }
    }

    int32_t dstIdx = -1;
    for (size_t i = 0; i < m_wirelessAddrs.size(); ++i)
    {
        if (m_wirelessAddrs[i] == dst) { dstIdx = static_cast<int32_t>(i); break; }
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
            if (d < bestD) { bestD = d; bestGw = g; }
        }
        dstPos = pos[bestGw];
    }

    double dUDst = CalculateDistance(pos[u], dstPos);
    struct Cand { size_t j; Ipv4Address ip; double q; double r; };
    std::vector<Cand> cands;
    cands.reserve(n);

    for (size_t j = 0; j < n; ++j)
    {
        if (static_cast<int32_t>(j) == u) continue;
        bool visited = (j < 64) && ((visitedMask & (uint64_t(1) << j)) != 0);
        if (visited) continue;
        double dist = CalculateDistance(pos[u], pos[j]);
        if (dist > m_radioRange) continue;

        double prob = m_neighborTable.LookupSuccessProb(dist, m_radioRange);
        double tIj = NeighborTable::PredictLinkLifetime(pos[u], vel[u], pos[j], vel[j], m_radioRange);
        double ltNorm = std::min(1.0, tIj / 30.0);
        double prog = std::clamp((dUDst - CalculateDistance(pos[j], dstPos)) / m_areaSide, -1.0, 1.0);
        bool isDst = (dstIdx >= 0) ? (static_cast<int32_t>(j) == dstIdx) : (j >= m_nUavs);

        // Proper Q-Routing update: +1.0 terminal reward at gateway, small negative step cost otherwise
        double quality = 0.4 * ltNorm + 0.3 * prob + 0.3 * std::max(0.0, prog);
        double reward = isDst ? (0.8 + 0.2 * prob) : (-0.12 + 0.08 * quality);
        double initQ = isDst ? (0.8 + 0.2 * prob) : (0.55 * quality);
        auto key = std::make_pair(dst, m_wirelessAddrs[j]);
        auto it = m_qTable.find(key);
        double qVal = (it != m_qTable.end()) ? it->second : initQ;
        cands.push_back({j, m_wirelessAddrs[j], qVal, reward});
    }
    if (cands.empty()) return false;

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    size_t chosen = 0;
    if (uni(m_rng) < m_epsilon && cands.size() > 1)
    {
        std::uniform_int_distribution<size_t> idxDist(0, cands.size() - 1);
        chosen = idxDist(m_rng);
    }
    else
    {
        for (size_t k = 1; k < cands.size(); ++k)
        {
            if (cands[k].q > cands[chosen].q) chosen = k;
        }
    }

    // Standard tabular Q-update (terminal gateway hop needs no bootstrapping)
    bool chosenIsDst = (dstIdx >= 0) ? (static_cast<int32_t>(cands[chosen].j) == dstIdx) : (cands[chosen].j >= m_nUavs);
    double maxNextQ = 0.0;
    if (!chosenIsDst)
    {
        if (auto nextQl = m_wirelessNodes[cands[chosen].j]->GetObject<QlearningRouting>())
        {
            for (const auto& kv : nextQl->m_qTable)
            {
                if (kv.first.first == dst && kv.second > maxNextQ) maxNextQ = kv.second;
            }
        }
    }
    auto key = std::make_pair(dst, cands[chosen].ip);
    double oldQ = cands[chosen].q;
    double target = chosenIsDst ? cands[chosen].r : (cands[chosen].r + 0.85 * maxNextQ);
    m_qTable[key] = std::clamp((1.0 - m_alpha) * oldQ + m_alpha * target, -1.0, 1.0);

    outNext = cands[chosen].ip;
    return true;
}

Ptr<Ipv4Route>
QlearningRouting::RouteOutput(Ptr<Packet> p,
                              const Ipv4Header& header,
                              Ptr<NetDevice> oif,
                              Socket::SocketErrno& sockerr)
{
    if (!m_ipv4 || !p)
    {
        sockerr = Socket::ERROR_NOROUTETOHOST;
        return nullptr;
    }
    Ipv4Address dst = header.GetDestination();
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

    BackupTag tag;
    p->PeekPacketTag(tag);
    int32_t selfIdx = FindSelfIndex();
    if (selfIdx >= 0) tag.MarkVisited(static_cast<uint32_t>(selfIdx));

    Ipv4Address nextHop;
    if (!SelectNextHop(dst, tag.GetVisitedMask(), nextHop))
    {
        sockerr = Socket::ERROR_NOROUTETOHOST;
        return nullptr;
    }
    p->ReplacePacketTag(tag);
    sockerr = Socket::ERROR_NOTERROR;
    return MakeRoute(dst, nextHop, m_wirelessIface);
}

bool
QlearningRouting::RouteInput(Ptr<const Packet> p,
                             const Ipv4Header& header,
                             Ptr<const NetDevice> idev,
                             const UnicastForwardCallback& ucb,
                             const MulticastForwardCallback& mcb,
                             const LocalDeliverCallback& lcb,
                             const ErrorCallback& ecb)
{
    if (!m_ipv4) return false;
    Ipv4Address dst = header.GetDestination();
    uint32_t iif = m_ipv4->GetInterfaceForDevice(idev);

    if (m_ipv4->IsDestinationAddress(dst, iif) || dst.IsBroadcast() || dst == Ipv4Address("10.1.255.255"))
    {
        lcb(p, header, iif);
        return true;
    }
    if (dst.IsMulticast() || dst.IsLocalMulticast()) return false;

    if (iif == m_wirelessIface)
    {
        auto wt = m_wiredTargets.find(dst);
        if (wt != m_wiredTargets.end())
        {
            ucb(MakeRoute(dst, wt->second.first, wt->second.second), p->Copy(), header);
            return true;
        }
    }
    if (header.GetTtl() <= 1) return false;

    Ptr<Packet> copy = p->Copy();
    BackupTag tag;
    copy->PeekPacketTag(tag);
    int32_t selfIdx = FindSelfIndex();
    if (selfIdx >= 0) tag.MarkVisited(static_cast<uint32_t>(selfIdx));

    Ipv4Address nextHop;
    if (!SelectNextHop(dst, tag.GetVisitedMask(), nextHop)) return false;
    copy->ReplacePacketTag(tag);
    ucb(MakeRoute(dst, nextHop, m_wirelessIface), copy, header);
    return true;
}

void QlearningRouting::NotifyInterfaceUp(uint32_t) {}
void QlearningRouting::NotifyInterfaceDown(uint32_t) {}
void QlearningRouting::NotifyAddAddress(uint32_t, Ipv4InterfaceAddress) {}
void QlearningRouting::NotifyRemoveAddress(uint32_t, Ipv4InterfaceAddress) {}
void QlearningRouting::SetIpv4(Ptr<Ipv4> ipv4) { m_ipv4 = ipv4; }

void
QlearningRouting::PrintRoutingTable(Ptr<OutputStreamWrapper> stream, Time::Unit) const
{
    *stream->GetStream() << "QlearningRouting: entries=" << m_qTable.size() << "\n";
}

} // namespace sgmarl
} // namespace ns3
