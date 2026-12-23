#include "neighbor-table.h"
#include "ns3/simulator.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace ns3 {
namespace sgmarl {

NeighborTable::NeighborTable() = default;

void
NeighborTable::LoadChannelTable(const std::string& csvPath)
{
    m_channelTable.clear();
    std::ifstream in(csvPath);
    if (!in.is_open())
    {
        return;
    }
    std::string line;
    std::getline(in, line); // skip header
    while (std::getline(in, line))
    {
        if (line.empty())
        {
            continue;
        }
        std::stringstream ss(line);
        std::string col0, col1, col2, col3;
        if (std::getline(ss, col0, ',') && std::getline(ss, col1, ',') &&
            std::getline(ss, col2, ',') && std::getline(ss, col3, ','))
        {
            try
            {
                m_channelTable.emplace_back(std::stod(col0), std::stod(col3));
            }
            catch (...)
            {
            }
        }
    }
    std::sort(m_channelTable.begin(), m_channelTable.end());
}

double
NeighborTable::LookupSuccessProb(double distMeters, double radioRange) const
{
    if (distMeters > radioRange)
    {
        return 0.0;
    }
    if (!m_channelTable.empty())
    {
        if (distMeters <= m_channelTable.front().first)
        {
            return m_channelTable.front().second;
        }
        if (distMeters >= m_channelTable.back().first)
        {
            return m_channelTable.back().second;
        }
        for (size_t k = 1; k < m_channelTable.size(); ++k)
        {
            if (distMeters <= m_channelTable[k].first)
            {
                double d0 = m_channelTable[k - 1].first;
                double p0 = m_channelTable[k - 1].second;
                double d1 = m_channelTable[k].first;
                double p1 = m_channelTable[k].second;
                double t = (distMeters - d0) / std::max(1e-6, d1 - d0);
                return std::clamp(p0 + t * (p1 - p0), 0.0, 1.0);
            }
        }
    }
    double ratio = distMeters / std::max(1.0, radioRange);
    return std::clamp(1.0 - 0.85 * std::pow(ratio, 3.0), 0.05, 1.0);
}

double
NeighborTable::PredictLinkLifetime(const Vector& pi,
                                   const Vector& vi,
                                   const Vector& pj,
                                   const Vector& vj,
                                   double radioRange)
{
    Vector d(pj.x - pi.x, pj.y - pi.y, pj.z - pi.z);
    Vector v(vj.x - vi.x, vj.y - vi.y, vj.z - vi.z);
    double d2 = d.x * d.x + d.y * d.y + d.z * d.z;
    double r2 = radioRange * radioRange;
    if (d2 >= r2)
    {
        return 0.0;
    }
    double v2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (v2 < 1e-6)
    {
        return 30.0;
    }
    double dv = d.x * v.x + d.y * v.y + d.z * v.z;
    double disc = dv * dv - v2 * (d2 - r2);
    if (disc <= 0.0)
    {
        return 0.0;
    }
    double t = (-dv + std::sqrt(disc)) / v2;
    return std::clamp(t, 0.0, 30.0);
}

void
NeighborTable::MarkDown(Ipv4Address addr, Time duration)
{
    m_downUntil[addr] = Simulator::Now() + duration;
}

bool
NeighborTable::IsMarkedDown(Ipv4Address addr) const
{
    auto it = m_downUntil.find(addr);
    if (it == m_downUntil.end())
    {
        return false;
    }
    return Simulator::Now() < it->second;
}

} // namespace sgmarl
} // namespace ns3
