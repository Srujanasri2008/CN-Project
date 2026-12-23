#ifndef SR_HEADER_H
#define SR_HEADER_H

#include "ns3/header.h"
#include "ns3/ipv4-address.h"
#include <vector>

namespace ns3 {
namespace sgmarl {

class SrHeader : public Header
{
  public:
    SrHeader();
    ~SrHeader() override = default;

    static TypeId GetTypeId();
    TypeId GetInstanceTypeId() const override;

    void SetHops(const std::vector<Ipv4Address>& hops);
    const std::vector<Ipv4Address>& GetHops() const;
    void SetNextHopIndex(uint8_t idx);
    uint8_t GetNextHopIndex() const;
    bool HasNextHop() const;
    Ipv4Address GetCurrentNextHop() const;

    void Print(std::ostream& os) const override;
    uint32_t GetSerializedSize() const override;
    void Serialize(Buffer::Iterator start) const override;
    uint32_t Deserialize(Buffer::Iterator start) override;

  private:
    uint8_t m_nextHopIdx;
    std::vector<Ipv4Address> m_hops;
};

} // namespace sgmarl
} // namespace ns3

#endif // SR_HEADER_H
