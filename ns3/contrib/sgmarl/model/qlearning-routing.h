#ifndef QLEARNING_ROUTING_H
#define QLEARNING_ROUTING_H

#include "backup-tag.h"
#include "neighbor-table.h"
#include "ns3/ipv4-routing-protocol.h"
#include "ns3/ipv4.h"
#include "ns3/node.h"
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace ns3 {
namespace sgmarl {

class QlearningRouting : public Ipv4RoutingProtocol
{
  public:
    QlearningRouting();
    ~QlearningRouting() override = default;

    static TypeId GetTypeId();

    void LoadChannelTable(const std::string& csvPath);
    void SetTopologyContext(const std::vector<Ptr<Node>>& wirelessNodes,
                            const std::vector<Ipv4Address>& wirelessAddrs,
                            uint32_t nUavs,
                            double areaSide,
                            double radioRange);
    void SetWirelessInterface(uint32_t iface);
    void SetWiredGatewayTarget(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface);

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
    int32_t FindSelfIndex() const;
    bool SelectNextHop(Ipv4Address dst, uint64_t visitedMask, Ipv4Address& outNext);

    Ptr<Ipv4> m_ipv4;
    uint32_t m_wirelessIface{1};
    std::vector<Ptr<Node>> m_wirelessNodes;
    std::vector<Ipv4Address> m_wirelessAddrs;
    std::map<Ipv4Address, std::pair<Ipv4Address, uint32_t>> m_wiredTargets;
    uint32_t m_nUavs{10};
    double m_areaSide{1500.0};
    double m_radioRange{450.0};
    double m_alpha{0.3};
    double m_gamma{0.9};
    double m_epsilon{0.05};

    NeighborTable m_neighborTable;
    std::map<std::pair<Ipv4Address, Ipv4Address>, double> m_qTable;
    std::mt19937 m_rng{42};
};

} // namespace sgmarl
} // namespace ns3

#endif // QLEARNING_ROUTING_H
