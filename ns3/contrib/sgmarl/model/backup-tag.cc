#include "backup-tag.h"

namespace ns3 {
namespace sgmarl {

NS_OBJECT_ENSURE_REGISTERED(BackupTag);

BackupTag::BackupTag()
    : m_primary(Ipv4Address::GetAny()),
      m_backup(Ipv4Address::GetAny()),
      m_retryCount(0),
      m_hopCount(0),
      m_visitedMask(0)
{
}

TypeId
BackupTag::GetTypeId()
{
    static TypeId tid = TypeId("ns3::sgmarl::BackupTag")
                            .SetParent<Tag>()
                            .SetGroupName("SgMarl")
                            .AddConstructor<BackupTag>();
    return tid;
}

TypeId
BackupTag::GetInstanceTypeId() const
{
    return GetTypeId();
}

uint32_t
BackupTag::GetSerializedSize() const
{
    return 4 + 4 + 1 + 1 + 8;
}

void
BackupTag::Serialize(TagBuffer i) const
{
    i.WriteU32(m_primary.Get());
    i.WriteU32(m_backup.Get());
    i.WriteU8(m_retryCount);
    i.WriteU8(m_hopCount);
    i.WriteU64(m_visitedMask);
}

void
BackupTag::Deserialize(TagBuffer i)
{
    m_primary = Ipv4Address(i.ReadU32());
    m_backup = Ipv4Address(i.ReadU32());
    m_retryCount = i.ReadU8();
    m_hopCount = i.ReadU8();
    m_visitedMask = i.ReadU64();
}

void
BackupTag::Print(std::ostream& os) const
{
    os << "primary=" << m_primary << " backup=" << m_backup
       << " retries=" << static_cast<uint32_t>(m_retryCount)
       << " hops=" << static_cast<uint32_t>(m_hopCount);
}

} // namespace sgmarl
} // namespace ns3
