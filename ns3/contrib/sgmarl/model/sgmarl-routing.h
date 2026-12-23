#ifndef SGMARL_ROUTING_H
#define SGMARL_ROUTING_H

#include "backup-tag.h"
#include "neighbor-table.h"
#include "ns3/ipv4-routing-protocol.h"
#include "ns3/ipv4.h"
#include "ns3/node.h"
#include "ns3/wifi-mac.h"
#include "ns3/wifi-mpdu.h"
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ns3 {
namespace sgmarl {

struct TorchActorImpl;

class SgMarlRouting : public Ipv4RoutingProtocol
{
  public:
    SgMarlRouting();
    ~SgMarlRouting() override;

    static TypeId GetTypeId();

    bool LoadModel(const std::string& modelPath);
    void LoadChannelTable(const std::string& csvPath);
    void SetTopologyContext(const std::vector<Ptr<Node>>& wirelessNodes,
                            const std::vector<Ipv4Address>& wirelessAddrs,
                            uint32_t nUavs,
                            double areaSide,
                            double radioRange,
                            double minLinkLifetime);
    void SetWirelessInterface(uint32_t iface);
    void SetWiredGatewayTarget(Ipv4Address dst, Ipv4Address nextHop, uint32_t outIface);
    void SetUseBackup(bool enable);
    void SetNodeFeatDim(uint32_t dim) { m_nodeFeatDim = dim; }
    void SetBreakCallback(std::function<void(Ipv4Address, uint16_t)> cb) { m_breakCallback = cb; }

    uint64_t GetDroppedCount() const { return m_droppedNoRoute + m_droppedTtl; }
    uint64_t GetDroppedNoRoute() const { return m_droppedNoRoute; }
    uint64_t GetDroppedTtl() const { return m_droppedTtl; }
    uint64_t GetTagHits() const { return m_tagHits; }
    uint64_t GetTagMisses() const { return m_tagMisses; }
    uint64_t GetInferenceCount() const { return m_inferenceCount; }
    uint64_t GetMacFailures() const { return m_macFailures; }
    uint64_t GetRepairSuccess() const { return m_repairSuccess; }
    uint64_t GetRepairRequery() const { return m_repairRequery; }
    uint64_t GetRepairFailed() const { return m_repairFailed; }
    const std::map<int, uint64_t>& GetDropReasons() const { return m_dropReasons; }
    double GetAvgInferenceTimeMs() const;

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
    void AttachWifiMacCallback();
    void NotifyTxError(WifiMacDropReason reason, Ptr<const WifiMpdu> mpdu);
    void DoRepairForward(Ptr<Packet> pkt, Ipv4Header ipHdr, Ipv4Address nextHop);
    bool SelectNextHop(Ipv4Address dst,
                       uint64_t visitedMask,
                       uint8_t trafficClass,
                       Ipv4Address& outPrimary,
                       Ipv4Address& outBackup);

    Ptr<Ipv4> m_ipv4;
    uint32_t m_wirelessIface;
    std::vector<Ptr<Node>> m_wirelessNodes;
    std::vector<Ipv4Address> m_wirelessAddrs;
    std::map<Ipv4Address, std::pair<Ipv4Address, uint32_t>> m_wiredTargets;
    uint32_t m_nUavs;
    double m_areaSide;
    double m_radioRange;
    double m_minLinkLifetime;
    bool m_useBackup;
    uint32_t m_nodeFeatDim{12};

    struct RouteCacheEntry
    {
        Ipv4Address primary;
        Ipv4Address backup;
        Time expiry;
    };
    std::map<std::pair<Ipv4Address, uint64_t>, RouteCacheEntry> m_routeCache;
    NeighborTable m_neighborTable;
    std::shared_ptr<TorchActorImpl> m_actor;

    uint64_t m_droppedNoRoute;
    uint64_t m_droppedTtl;
    uint64_t m_tagHits;
    uint64_t m_tagMisses;
    uint64_t m_inferenceCount;
    double m_totalInferenceMs;
    bool m_macCallbackAttached;
    uint64_t m_macFailures;
    uint64_t m_repairSuccess;
    uint64_t m_repairRequery;
    uint64_t m_repairFailed;
    std::map<Ipv4Address, std::pair<uint32_t, Time>> m_failStreaks;
    std::map<int, uint64_t> m_dropReasons;
    std::function<void(Ipv4Address, uint16_t)> m_breakCallback;
};

} // namespace sgmarl
} // namespace ns3

#endif // SGMARL_ROUTING_H
