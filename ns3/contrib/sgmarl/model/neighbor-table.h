#ifndef SGMARL_NEIGHBOR_TABLE_H
#define SGMARL_NEIGHBOR_TABLE_H

#include "ns3/ipv4-address.h"
#include "ns3/nstime.h"
#include "ns3/vector.h"
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ns3 {
namespace sgmarl {

class NeighborTable
{
  public:
    NeighborTable();

    void LoadChannelTable(const std::string& csvPath);
    double LookupSuccessProb(double distMeters, double radioRange) const;
    static double PredictLinkLifetime(const Vector& pi,
                                      const Vector& vi,
                                      const Vector& pj,
                                      const Vector& vj,
                                      double radioRange);

    void MarkDown(Ipv4Address addr, Time duration);
    bool IsMarkedDown(Ipv4Address addr) const;

  private:
    std::vector<std::pair<double, double>> m_channelTable;
    std::map<Ipv4Address, Time> m_downUntil;
};

} // namespace sgmarl
} // namespace ns3

#endif // SGMARL_NEIGHBOR_TABLE_H
