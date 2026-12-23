#include "ns3/node.h"
#include "rlsr-helper.h"
#include "ns3/rlsr-routing.h"

namespace ns3 {
namespace sgmarl {

RlsrHelper::RlsrHelper()
{
    m_factory.SetTypeId(RlsrRouting::GetTypeId());
}

RlsrHelper*
RlsrHelper::Copy() const
{
    return new RlsrHelper(*this);
}

Ptr<Ipv4RoutingProtocol>
RlsrHelper::Create(Ptr<Node> node) const
{
    Ptr<RlsrRouting> agent = m_factory.Create<RlsrRouting>();
    node->AggregateObject(agent);
    return agent;
}

} // namespace sgmarl
} // namespace ns3
