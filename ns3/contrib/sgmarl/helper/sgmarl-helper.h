#ifndef SGMARL_HELPER_H
#define SGMARL_HELPER_H

#include "ns3/ipv4-routing-helper.h"

namespace ns3 {
namespace sgmarl {

class SgMarlHelper : public Ipv4RoutingHelper
{
  public:
    SgMarlHelper() = default;
    SgMarlHelper* Copy() const override;
    Ptr<Ipv4RoutingProtocol> Create(Ptr<Node> node) const override;
};

} // namespace sgmarl
} // namespace ns3

#endif // SGMARL_HELPER_H
