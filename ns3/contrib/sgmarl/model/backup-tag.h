#ifndef SGMARL_BACKUP_TAG_H
#define SGMARL_BACKUP_TAG_H

#include "ns3/ipv4-address.h"
#include "ns3/tag.h"
#include <cstdint>

namespace ns3 {
namespace sgmarl {

class BackupTag : public Tag
{
  public:
    BackupTag();

    static TypeId GetTypeId();
    TypeId GetInstanceTypeId() const override;
    uint32_t GetSerializedSize() const override;
    void Serialize(TagBuffer i) const override;
    void Deserialize(TagBuffer i) override;
    void Print(std::ostream& os) const override;

    void SetPrimary(Ipv4Address addr) { m_primary = addr; }
    Ipv4Address GetPrimary() const { return m_primary; }

    void SetBackup(Ipv4Address addr) { m_backup = addr; }
    Ipv4Address GetBackup() const { return m_backup; }

    void SetRetryCount(uint8_t retries) { m_retryCount = retries; }
    uint8_t GetRetryCount() const { return m_retryCount; }

    void SetHopCount(uint8_t hops) { m_hopCount = hops; }
    uint8_t GetHopCount() const { return m_hopCount; }

    void SetVisitedMask(uint64_t mask) { m_visitedMask = mask; }
    uint64_t GetVisitedMask() const { return m_visitedMask; }

    void MarkVisited(uint32_t nodeIdx)
    {
        if (nodeIdx < 64)
        {
            m_visitedMask |= (uint64_t(1) << nodeIdx);
        }
    }

    bool IsVisited(uint32_t nodeIdx) const
    {
        return (nodeIdx < 64) && ((m_visitedMask & (uint64_t(1) << nodeIdx)) != 0);
    }

  private:
    Ipv4Address m_primary;
    Ipv4Address m_backup;
    uint8_t m_retryCount;
    uint8_t m_hopCount;
    uint64_t m_visitedMask;
};

} // namespace sgmarl
} // namespace ns3

#endif // SGMARL_BACKUP_TAG_H
