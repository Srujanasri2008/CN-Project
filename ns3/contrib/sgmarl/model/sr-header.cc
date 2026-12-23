#include "sr-header.h"

namespace ns3 {
namespace sgmarl {

NS_OBJECT_ENSURE_REGISTERED(SrHeader);

SrHeader::SrHeader()
    : m_nextHopIdx(0)
{
}

TypeId
SrHeader::GetTypeId()
{
    static TypeId tid = TypeId("ns3::sgmarl::SrHeader")
                            .SetParent<Header>()
                            .SetGroupName("SgMarl")
                            .AddConstructor<SrHeader>();
    return tid;
}

TypeId
SrHeader::GetInstanceTypeId() const
{
    return GetTypeId();
}

void
SrHeader::SetHops(const std::vector<Ipv4Address>& hops)
{
    m_hops = hops;
}

const std::vector<Ipv4Address>&
SrHeader::GetHops() const
{
    return m_hops;
}

void
SrHeader::SetNextHopIndex(uint8_t idx)
{
    m_nextHopIdx = idx;
}

uint8_t
SrHeader::GetNextHopIndex() const
{
    return m_nextHopIdx;
}

bool
SrHeader::HasNextHop() const
{
    return m_nextHopIdx < m_hops.size();
}

Ipv4Address
SrHeader::GetCurrentNextHop() const
{
    return HasNextHop() ? m_hops[m_nextHopIdx] : Ipv4Address::GetZero();
}

void
SrHeader::Print(std::ostream& os) const
{
    os << "SrHeader(idx=" << static_cast<uint32_t>(m_nextHopIdx) << ", hops=[";
    for (size_t i = 0; i < m_hops.size(); ++i)
    {
        if (i > 0) os << "->";
        os << m_hops[i];
    }
    os << "])";
}

uint32_t
SrHeader::GetSerializedSize() const
{
    return 2 + 4 * static_cast<uint32_t>(m_hops.size());
}

void
SrHeader::Serialize(Buffer::Iterator start) const
{
    start.WriteU8(m_nextHopIdx);
    start.WriteU8(static_cast<uint8_t>(m_hops.size()));
    for (const auto& ip : m_hops)
    {
        start.WriteHtonU32(ip.Get());
    }
}

uint32_t
SrHeader::Deserialize(Buffer::Iterator start)
{
    m_nextHopIdx = start.ReadU8();
    uint8_t count = start.ReadU8();
    m_hops.clear();
    m_hops.reserve(count);
    for (uint8_t i = 0; i < count; ++i)
    {
        m_hops.emplace_back(start.ReadNtohU32());
    }
    return GetSerializedSize();
}

} // namespace sgmarl
} // namespace ns3
