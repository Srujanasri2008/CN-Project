#ifndef RLSR_HELPER_H
#define RLSR_HELPER_H

#include "ns3/ipv4-routing-helper.h"
#include "ns3/object-factory.h"

namespace ns3 {
namespace sgmarl {

class RlsrHelper : public Ipv4RoutingHelper
{
  public:
    RlsrHelper();
    RlsrHelper* Copy() const override;
    Ptr<Ipv4RoutingProtocol> Create(Ptr<Node> node) const override;

  private:
    ObjectFactory m_factory;
};

} // namespace sgmarl
} // namespace ns3

#endif // RLSR_HELPER_H
