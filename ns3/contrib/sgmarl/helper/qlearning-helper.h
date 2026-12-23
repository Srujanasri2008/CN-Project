#ifndef QLEARNING_HELPER_H
#define QLEARNING_HELPER_H

#include "ns3/ipv4-routing-helper.h"

namespace ns3 {
namespace sgmarl {

class QlearningHelper : public Ipv4RoutingHelper
{
  public:
    QlearningHelper() = default;
    ~QlearningHelper() override = default;
    QlearningHelper* Copy() const override;
    Ptr<Ipv4RoutingProtocol> Create(Ptr<Node> node) const override;
};

} // namespace sgmarl
} // namespace ns3

#endif // QLEARNING_HELPER_H
