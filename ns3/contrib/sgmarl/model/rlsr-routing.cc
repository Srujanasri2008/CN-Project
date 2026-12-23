#include "rlsr-routing.h"
#include "ns3/ipv4-route.h"
#include "ns3/log.h"
#include "ns3/net-device.h"
#include "ns3/udp-header.h"

namespace ns3 {
namespace sgmarl {

NS_LOG_COMPONENT_DEFINE("RlsrRouting");
NS_OBJECT_ENSURE_REGISTERED(RlsrRouting);

RlsrRouting::RlsrRouting()
    : m_ipv4(nullptr),
      m_wirelessIface(1),
      m_droppedNoRoute(0)
{
}

TypeId
RlsrRouting::GetTypeId()
{
    static TypeId tid = TypeId("ns3::sgmarl::RlsrRouting")
                            .SetParent<Ipv4RoutingProtocol>()
                            .SetGroupName("SgMarl")
                            .AddConstructor<RlsrRouting>();
    return tid;
}

void RlsrRouting::SetRoute(Ipv4Address dst, const std::vector<Ipv4Address>& hops)
{
    m_routes[dst] = hops;
}

void RlsrRouting::ClearRoutes() { m_routes.clear(); }
void RlsrRouting::SetWirelessInterface(uint32_t iface) { m_wirelessIface = iface; }

void RlsrRouting::SetWiredGatewayTarget(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface)
{
    m_wiredTargets[dst] = {nextHop, outIface};
}

uint64_t RlsrRouting::GetDroppedCount() const { return m_droppedNoRoute; }

Ptr<Ipv4Route>
RlsrRouting::MakeRoute(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface) const
{
    Ptr<Ipv4Route> rt = Create<Ipv4Route>();
    rt->SetDestination(dst);
    rt->SetGateway(nextHop);
    rt->SetSource(m_ipv4->GetAddress(outIface, 0).GetLocal());
    rt->SetOutputDevice(m_ipv4->GetNetDevice(outIface));
    return rt;
}

Ptr<Ipv4Route>
RlsrRouting::RouteOutput(Ptr<Packet> p,
                         const Ipv4Header& header,
                         Ptr<NetDevice> oif,
                         Socket::SocketErrno& sockerr)
{
    if (!m_ipv4 || !p || header.GetProtocol() != 17)
    {
        sockerr = Socket::ERROR_NOROUTETOHOST;
        return nullptr;
    }

    Ipv4Address dst = header.GetDestination();
    auto it = m_routes.find(dst);
    if (it == m_routes.end() || it->second.empty())
    {
        m_droppedNoRoute++;
        sockerr = Socket::ERROR_NOROUTETOHOST;
        return nullptr;
    }

    SrHeader sr;
    sr.SetHops(it->second);
    sr.SetNextHopIndex(0);
    p->AddHeader(sr);

    sockerr = Socket::ERROR_NOTERROR;
    return MakeRoute(dst, it->second[0], m_wirelessIface);
}

bool
RlsrRouting::RouteInput(Ptr<const Packet> p,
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

    if (m_ipv4->IsDestinationAddress(dst, iif))
    {
        lcb(p, header, iif);
        return true;
    }

    if (header.GetProtocol() != 17 || iif != m_wirelessIface)
    {
        return false;
    }

    Ptr<Packet> copy = p->Copy();
    UdpHeader udp;
    if (!copy->RemoveHeader(udp)) return false;
    SrHeader sr;
    if (!copy->RemoveHeader(sr)) return false;

    uint8_t nextIdx = sr.GetNextHopIndex() + 1;
    if (nextIdx < sr.GetHops().size())
    {
        sr.SetNextHopIndex(nextIdx);
        copy->AddHeader(sr);
        copy->AddHeader(udp);
        Ipv4Address nextHop = sr.GetHops()[nextIdx];
        ucb(MakeRoute(dst, nextHop, m_wirelessIface), copy, header);
        return true;
    }

    // Reached final wireless hop (gateway): strip SrHeader and forward to wired sink
    auto wt = m_wiredTargets.find(dst);
    if (wt != m_wiredTargets.end())
    {
        copy->AddHeader(udp);
        ucb(MakeRoute(dst, wt->second.first, wt->second.second), copy, header);
        return true;
    }

    m_droppedNoRoute++;
    return false;
}

void RlsrRouting::NotifyInterfaceUp(uint32_t) {}
void RlsrRouting::NotifyInterfaceDown(uint32_t) {}
void RlsrRouting::NotifyAddAddress(uint32_t, Ipv4InterfaceAddress) {}
void RlsrRouting::NotifyRemoveAddress(uint32_t, Ipv4InterfaceAddress) {}
void RlsrRouting::SetIpv4(Ptr<Ipv4> ipv4) { m_ipv4 = ipv4; }

void
RlsrRouting::PrintRoutingTable(Ptr<OutputStreamWrapper> stream, Time::Unit) const
{
    *stream->GetStream() << "RlsrRouting: " << m_routes.size() << " active source routes, "
                         << m_droppedNoRoute << " dropped\n";
}

} // namespace sgmarl
} // namespace ns3
