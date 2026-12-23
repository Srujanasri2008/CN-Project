#ifndef RLSR_ROUTING_H
#define RLSR_ROUTING_H

#include "ns3/ipv4-routing-protocol.h"
#include "ns3/ipv4.h"
#include "sr-header.h"
#include <map>
#include <vector>

namespace ns3 {
namespace sgmarl {

class RlsrRouting : public Ipv4RoutingProtocol
{
  public:
    RlsrRouting();
    ~RlsrRouting() override = default;

    static TypeId GetTypeId();

    void SetRoute(Ipv4Address dst, const std::vector<Ipv4Address>& hops);
    void ClearRoutes();
    void SetWirelessInterface(uint32_t iface);
    void SetWiredGatewayTarget(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface);
    uint64_t GetDroppedCount() const;

    Ptr<Ipv4Route> RouteOutput(Ptr<Packet> p,
                               const Ipv4Header& header,
                               Ptr<NetDevice> oif,
                               Socket::SocketErrno& sockerr) override;
    bool RouteInput(Ptr<const Packet> p,
                    const Ipv4Header& header,
                    Ptr<const NetDevice> idev,
                    const UnicastForwardCallback& ucb,
                    const MulticastForwardCallback& mcb,
                    const LocalDeliverCallback& lcb,
                    const ErrorCallback& ecb) override;
    void NotifyInterfaceUp(uint32_t interface) override;
    void NotifyInterfaceDown(uint32_t interface) override;
    void NotifyAddAddress(uint32_t interface, Ipv4InterfaceAddress address) override;
    void NotifyRemoveAddress(uint32_t interface, Ipv4InterfaceAddress address) override;
    void SetIpv4(Ptr<Ipv4> ipv4) override;
    void PrintRoutingTable(Ptr<OutputStreamWrapper> stream,
                           Time::Unit unit = Time::S) const override;

  private:
    Ptr<Ipv4Route> MakeRoute(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface) const;

    Ptr<Ipv4> m_ipv4;
    uint32_t m_wirelessIface;
    std::map<Ipv4Address, std::vector<Ipv4Address>> m_routes;
    std::map<Ipv4Address, std::pair<Ipv4Address, uint32_t>> m_wiredTargets;
    uint64_t m_droppedNoRoute;
};

} // namespace sgmarl
} // namespace ns3

#endif // RLSR_ROUTING_H
